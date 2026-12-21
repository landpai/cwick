/* wemm_decode.m — bounded, native decoding for WeMM-Video media.
 *
 * Images go through ImageIO. AVAssetImageGenerator asks VideoToolbox for the
 * requested video frames, without decoding the whole clip or resizing it.
 * AVAssetReader extracts PCM and AudioToolbox downmixes/resamples it to mono
 * float32 at 16 kHz. All public buffers are malloc-owned; no framework object
 * escapes this file.
 */
#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <ImageIO/ImageIO.h>
#import <VideoToolbox/VideoToolbox.h>

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "wemm_decode.h"

#define WEMM_MAX_INPUT_BYTES (64u * 1024u * 1024u)
#define WEMM_MAX_IMAGE_SIDE 16384
#define WEMM_MAX_IMAGE_PIXELS (64u * 1024u * 1024u)
#define WEMM_MAX_FRAME_SIDE 16384
#define WEMM_MAX_FRAME_PIXELS (16u * 1024u * 1024u)
#define WEMM_MAX_VIDEO_PIXELS (384u * 1024u * 1024u)
#define WEMM_AUDIO_RATE 16000
#define WEMM_MAX_AUDIO_SECONDS 900.0
#define WEMM_MAX_AUDIO_SAMPLES ((int64_t)WEMM_AUDIO_RATE * 900 + 4096)
#define WEMM_MIN_FRAMES 4
#define WEMM_MAX_FRAMES 128
#define WEMM_VIDEO_BATCH 4
#define WEMM_SAMPLE_RATE 2.0

static void wemm_nserror(cwick_error *err, cwick_status status,
                         const char *what, NSError *detail) {
    if (!err || err->status != CWICK_OK) return;
    const char *text = detail.localizedDescription.UTF8String;
    if (text && *text)
        cwick_error_set(err, status, "%s: %s", what, text);
    else
        cwick_error_set(err, status, "%s", what);
}

static bool wemm_pixels_ok(int width, int height, size_t limit) {
    return width > 0 && height > 0 && width <= WEMM_MAX_FRAME_SIDE &&
           height <= WEMM_MAX_FRAME_SIDE &&
           (size_t)width <= limit / (size_t)height;
}

/* Quartz draws in RGBA; the public representation is tightly packed RGB24.
 * Transparency is composited onto black, so alpha never leaks into the model
 * input and the result does not depend on uninitialised context memory. */
static int wemm_rgb_image(CGImageRef image, double time_sec, wemm_frame *out,
                          size_t pixel_limit, size_t *total_pixels,
                          cwick_error *err) {
    int width = (int)CGImageGetWidth(image);
    int height = (int)CGImageGetHeight(image);
    if (!wemm_pixels_ok(width, height, pixel_limit) ||
        (total_pixels &&
         (size_t)width * (size_t)height > pixel_limit - *total_pixels)) {
        cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                        "decoded image exceeds the pixel budget");
        return -1;
    }

    size_t count = (size_t)width * (size_t)height;
    if (count > SIZE_MAX / 4 || count > SIZE_MAX / 3) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "decoded image is too large");
        return -1;
    }
    uint8_t *rgba = calloc(count, 4);
    uint8_t *rgb = malloc(count * 3);
    if (!rgba || !rgb) {
        free(rgba);
        free(rgb);
        cwick_error_set(err, CWICK_ERR_MEMORY,
                        "could not allocate the decoded image");
        return -1;
    }

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = cs ? CGBitmapContextCreate(
        rgba, (size_t)width, (size_t)height, 8, (size_t)width * 4, cs,
        kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big) : NULL;
    if (cs) CGColorSpaceRelease(cs);
    if (!ctx) {
        free(rgba);
        free(rgb);
        cwick_error_set(err, CWICK_ERR_STATE,
                        "could not create the RGB conversion context");
        return -1;
    }
    CGContextDrawImage(ctx, CGRectMake(0, 0, width, height), image);
    CGContextRelease(ctx);

    for (size_t i = 0; i < count; ++i) {
        rgb[i * 3] = rgba[i * 4];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    free(rgba);
    out->rgb = rgb;
    out->width = width;
    out->height = height;
    out->time_sec = time_sec;
    if (total_pixels) *total_pixels += count;
    return 0;
}

int wemm_decode_image(const uint8_t *data, size_t bytes, wemm_frame *out,
                      cwick_error *err) {
    if (err) cwick_error_clear(err);
    if (out) memset(out, 0, sizeof(*out));
    if (!data || !bytes || !out || bytes > WEMM_MAX_INPUT_BYTES) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "image data is empty, missing, or exceeds 64 MiB");
        return -1;
    }

    @autoreleasepool {
        @try {
            CFDataRef bytes_ref = CFDataCreate(kCFAllocatorDefault, data,
                                               (CFIndex)bytes);
            CGImageSourceRef source = bytes_ref
                ? CGImageSourceCreateWithData(bytes_ref, NULL) : NULL;
            if (bytes_ref) CFRelease(bytes_ref);
            if (!source || CGImageSourceGetCount(source) == 0) {
                if (source) CFRelease(source);
                cwick_error_set(err, CWICK_ERR_ARGUMENT,
                                "ImageIO could not read the image");
                return -1;
            }

            CFDictionaryRef properties =
                CGImageSourceCopyPropertiesAtIndex(source, 0, NULL);
            NSDictionary *info = properties
                ? (__bridge NSDictionary *)properties : nil;
            int width = [info[(NSString *)kCGImagePropertyPixelWidth] intValue];
            int height = [info[(NSString *)kCGImagePropertyPixelHeight] intValue];
            if (properties) CFRelease(properties);
            if (width <= 0 || height <= 0 ||
                width > WEMM_MAX_IMAGE_SIDE || height > WEMM_MAX_IMAGE_SIDE ||
                (size_t)width > WEMM_MAX_IMAGE_PIXELS / (size_t)height) {
                CFRelease(source);
                cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                                "image exceeds the decoded pixel budget");
                return -1;
            }

            /* A full-size thumbnail applies EXIF orientation without reducing
             * resolution. The later model preprocessing owns smart resizing. */
            NSDictionary *options = @{
                (NSString *)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
                (NSString *)kCGImageSourceCreateThumbnailWithTransform: @YES,
                (NSString *)kCGImageSourceThumbnailMaxPixelSize :
                    @(MAX(width, height)),
            };
            CGImageRef image = CGImageSourceCreateThumbnailAtIndex(source, 0,
                                                                   (__bridge CFDictionaryRef)options);
            CFRelease(source);
            if (!image) {
                cwick_error_set(err, CWICK_ERR_ARGUMENT,
                                "ImageIO could not decode the image");
                return -1;
            }
            int rc = wemm_rgb_image(image, 0.0, out, WEMM_MAX_IMAGE_PIXELS,
                                    NULL, err);
            CGImageRelease(image);
            return rc;
        } @catch (NSException *exception) {
            cwick_error_set(err, CWICK_ERR_STATE, "image decode failed: %s",
                            exception.reason.UTF8String ?: "framework exception");
            return -1;
        }
    }
}

/* AVFoundation's macOS asset parsers require a file URL. A mode-0600 mkstemp
 * file is kept alive with the asset and unlinked on every ARC cleanup path. */
@interface WEMMMediaTempFile : NSObject
@property(nonatomic, copy) NSString *path;
@end

@implementation WEMMMediaTempFile
- (void)dealloc { if (self.path) unlink(self.path.fileSystemRepresentation); }
@end

static NSString *wemm_extension(const uint8_t *data, size_t bytes) {
    if (bytes >= 12 && !memcmp(data + 4, "ftyp", 4)) return @"mp4";
    if (bytes >= 12 && !memcmp(data, "RIFF", 4) && !memcmp(data + 8, "WAVE", 4))
        return @"wav";
    if (bytes >= 3 && !memcmp(data, "ID3", 3)) return @"mp3";
    if (bytes >= 2 && data[0] == 0xff && (data[1] & 0xe0) == 0xe0)
        return (data[1] & 0x06) == 0 ? @"aac" : @"mp3";
    if (bytes >= 4 && !memcmp(data, "OggS", 4)) return @"ogg";
    if (bytes >= 4 && !memcmp(data, "fLaC", 4)) return @"flac";
    if (bytes >= 4 && !memcmp(data, "caff", 4)) return @"caf";
    return @"bin";
}

static AVURLAsset *wemm_asset(const uint8_t *data, size_t bytes,
                              WEMMMediaTempFile **temp_out, cwick_error *err) {
    NSString *directory = NSTemporaryDirectory();
    NSString *pattern = [directory stringByAppendingPathComponent:@"cwick-wemm-XXXXXX"];
    char *path = strdup(pattern.fileSystemRepresentation);
    if (!path) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "could not allocate a media path");
        return nil;
    }
    int fd = mkstemp(path);
    if (fd < 0) {
        cwick_error_set(err, CWICK_ERR_IO, "could not create a temporary media file");
        free(path);
        return nil;
    }
    size_t written = 0;
    while (written < bytes) {
        ssize_t n = write(fd, data + written, bytes - written);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        written += (size_t)n;
    }
    int saved_errno = errno;
    if (close(fd) != 0 && written == bytes) {
        saved_errno = errno;
        written = 0;
    }
    if (written != bytes) {
        unlink(path);
        free(path);
        cwick_error_set(err, CWICK_ERR_IO,
                        "could not write temporary media (%d)", saved_errno);
        return nil;
    }

    WEMMMediaTempFile *temp = [WEMMMediaTempFile new];
    temp.path = [NSString stringWithUTF8String:path];
    NSString *name = [temp.path stringByAppendingPathExtension:
        wemm_extension(data, bytes)];
    NSError *detail = nil;
    if (![[NSFileManager defaultManager] moveItemAtPath:temp.path
                                                  toPath:name error:&detail]) {
        unlink(path);
        free(path);
        wemm_nserror(err, CWICK_ERR_IO,
                     "could not name the temporary media", detail);
        return nil;
    }
    temp.path = name;
    free(path);
    AVURLAsset *asset = [[AVURLAsset alloc] initWithURL:[NSURL fileURLWithPath:name]
        options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
    *temp_out = temp;
    return asset;
}

static int wemm_asset_duration(AVAsset *asset, double *duration,
                               cwick_error *err) {
    @try {
        /* Synchronous property access performs the required asset load. The
         * older KVO waiting API is absent from recent SDK headers. */
        CMTime time = asset.duration;
        NSArray<AVAssetTrack *> *tracks = asset.tracks;
        double seconds = CMTIME_IS_NUMERIC(time) ? CMTimeGetSeconds(time) : NAN;
        if (tracks.count == 0) {
            cwick_error_set(err, CWICK_ERR_PARSE, "the media contains no tracks");
            return -1;
        }
        if (!isfinite(seconds) || seconds <= 0.0 ||
            seconds > WEMM_MAX_AUDIO_SECONDS + 1.0) {
            cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                            "media duration must be positive and at most 15 minutes");
            return -1;
        }
        *duration = seconds;
        return 0;
    } @catch (NSException *exception) {
        cwick_error_set(err, CWICK_ERR_PARSE, "could not open media: %s",
                        exception.reason.UTF8String ?: "framework exception");
        return -1;
    }
}

/* AudioConverter pulls interleaved float PCM from AVAssetReader on demand.
 * Keeping one sample buffer at a time bounds memory independently of codec
 * packet size. */
typedef struct {
    __unsafe_unretained AVAssetReader *reader;
    __unsafe_unretained AVAssetReaderTrackOutput *output;
    CMSampleBufferRef sample;
    const uint8_t *data;
    AudioStreamBasicDescription format;
    UInt32 frames;
    UInt32 offset;
    UInt32 byte_position;
    BOOL eof;
    OSStatus status;
} wemm_audio_feed;

static OSStatus wemm_audio_input(AudioConverterRef converter, UInt32 *packets,
                                 AudioBufferList *buffers,
                                 AudioStreamPacketDescription **descriptions,
                                 void *user) {
    (void)converter;
    (void)descriptions;
    wemm_audio_feed *feed = (wemm_audio_feed *)user;
    if (feed->status != noErr || feed->eof) {
        *packets = 0;
        return feed->status;
    }

    if (!feed->sample || feed->offset == feed->frames) {
        if (feed->sample) {
            CFRelease(feed->sample);
            feed->sample = NULL;
        }
        feed->sample = [feed->output copyNextSampleBuffer];
        if (!feed->sample) {
            feed->eof = YES;
            if (feed->reader.status == AVAssetReaderStatusFailed) {
                feed->status = (OSStatus)feed->reader.error.code;
                if (!feed->status) feed->status = -1;
            }
            *packets = 0;
            return feed->status;
        }

        CMItemCount frames = CMSampleBufferGetNumSamples(feed->sample);
        CMBlockBufferRef block = CMSampleBufferGetDataBuffer(feed->sample);
        size_t length = 0;
        char *base = NULL;
        if (frames <= 0 || frames > UINT32_MAX || !block ||
            CMBlockBufferGetDataPointer(block, 0, NULL, &length, &base) != noErr ||
            !base || length > UINT32_MAX) {
            CFRelease(feed->sample);
            feed->sample = NULL;
            feed->status = kAudioConverterErr_InvalidInputSize;
            *packets = 0;
            return feed->status;
        }
        uint64_t expected = (uint64_t)frames * feed->format.mBytesPerFrame;
        if (expected > length) {
            CFRelease(feed->sample);
            feed->sample = NULL;
            feed->status = kAudioConverterErr_InvalidInputSize;
            *packets = 0;
            return feed->status;
        }
        feed->data = (const uint8_t *)base;
        feed->frames = (UInt32)frames;
        feed->offset = 0;
        feed->byte_position = 0;
    }

    UInt32 count = MIN(*packets, feed->frames - feed->offset);
    UInt32 bytes = count * feed->format.mBytesPerFrame;
    buffers->mNumberBuffers = 1;
    buffers->mBuffers[0].mNumberChannels = feed->format.mChannelsPerFrame;
    buffers->mBuffers[0].mDataByteSize = bytes;
    buffers->mBuffers[0].mData = (void *)(feed->data + feed->byte_position);
    *packets = count;
    feed->offset += count;
    feed->byte_position += bytes;
    return noErr;
}

static int wemm_append_pcm(float **samples, int64_t *count, int64_t *capacity,
                           const float *source, UInt32 frames, cwick_error *err) {
    if (!frames) return 0;
    int64_t needed = *count + frames;
    if (needed > WEMM_MAX_AUDIO_SAMPLES) {
        cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                        "decoded audio exceeds the 15 minute budget");
        return -1;
    }
    if (needed > *capacity) {
        int64_t cap = *capacity ? *capacity : 16384;
        while (cap < needed) {
            if (cap > WEMM_MAX_AUDIO_SAMPLES / 2) {
                cap = WEMM_MAX_AUDIO_SAMPLES;
                break;
            }
            cap *= 2;
        }
        if ((uint64_t)cap > SIZE_MAX / sizeof(float)) {
            cwick_error_set(err, CWICK_ERR_MEMORY, "audio buffer is too large");
            return -1;
        }
        float *grown = realloc(*samples, (size_t)cap * sizeof(float));
        if (!grown) {
            cwick_error_set(err, CWICK_ERR_MEMORY,
                            "could not grow the decoded audio buffer");
            return -1;
        }
        *samples = grown;
        *capacity = cap;
    }
    memcpy(*samples + *count, source, (size_t)frames * sizeof(float));
    *count = needed;
    return 0;
}

static NSArray<AVAssetTrack *> *wemm_tracks(AVAsset *asset, AVMediaType type) {
    NSMutableArray<AVAssetTrack *> *matches = [NSMutableArray array];
    for (AVAssetTrack *track in asset.tracks) {
        if ([track.mediaType isEqualToString:type]) [matches addObject:track];
    }
    return matches;
}

static int wemm_decode_asset_audio(AVAsset *asset, BOOL required,
                                   wemm_pcm *out, cwick_error *err) {
    out->sample_rate = WEMM_AUDIO_RATE;
    NSArray<AVAssetTrack *> *tracks = wemm_tracks(asset, AVMediaTypeAudio);
    AVAssetTrack *track = nil;
    for (AVAssetTrack *candidate in tracks) {
        if (candidate.isEnabled) {
            track = candidate;
            break;
        }
    }
    if (!track) {
        if (required) {
            cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                            "the input contains no enabled audio track");
            return -1;
        }
        return 0;
    }

    NSArray *descriptions = track.formatDescriptions;
    if (descriptions.count == 0) {
        cwick_error_set(err, CWICK_ERR_PARSE, "audio track has no format description");
        return -1;
    }
    const AudioStreamBasicDescription *source =
        CMAudioFormatDescriptionGetStreamBasicDescription(
            (__bridge CMFormatDescriptionRef)descriptions[0]);
    if (!source || source->mSampleRate <= 0 || source->mChannelsPerFrame <= 0 ||
        source->mChannelsPerFrame > 64) {
        cwick_error_set(err, CWICK_ERR_UNSUPPORTED, "unsupported audio format");
        return -1;
    }

    AudioStreamBasicDescription in;
    memset(&in, 0, sizeof(in));
    in.mSampleRate = source->mSampleRate;
    in.mFormatID = kAudioFormatLinearPCM;
    in.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    in.mChannelsPerFrame = source->mChannelsPerFrame;
    in.mBitsPerChannel = 32;
    in.mFramesPerPacket = 1;
    in.mBytesPerFrame = in.mChannelsPerFrame * sizeof(float);
    in.mBytesPerPacket = in.mBytesPerFrame;

    AudioStreamBasicDescription converted;
    memset(&converted, 0, sizeof(converted));
    converted.mSampleRate = WEMM_AUDIO_RATE;
    converted.mFormatID = kAudioFormatLinearPCM;
    converted.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    converted.mChannelsPerFrame = 1;
    converted.mBitsPerChannel = 32;
    converted.mFramesPerPacket = 1;
    converted.mBytesPerFrame = sizeof(float);
    converted.mBytesPerPacket = sizeof(float);

    AudioConverterRef converter = NULL;
    OSStatus os_rc = AudioConverterNew(&in, &converted, &converter);
    if (os_rc != noErr || !converter) {
        cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                        "AudioToolbox could not open the audio converter (%d)",
                        (int)os_rc);
        return -1;
    }
    NSError *reader_error = nil;
    AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:asset
                                                        error:&reader_error];
    if (!reader) {
        AudioConverterDispose(converter);
        wemm_nserror(err, CWICK_ERR_PARSE,
                     "could not create the audio reader", reader_error);
        return -1;
    }
    NSDictionary *settings = @{
        AVFormatIDKey : @(kAudioFormatLinearPCM),
        AVSampleRateKey : @(in.mSampleRate),
        AVNumberOfChannelsKey : @(in.mChannelsPerFrame),
        AVLinearPCMBitDepthKey : @32,
        AVLinearPCMIsFloatKey : @YES,
        AVLinearPCMIsBigEndianKey : @NO,
        AVLinearPCMIsNonInterleavedKey : @NO,
    };
    AVAssetReaderTrackOutput *output =
        [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track
                                                  outputSettings:settings];
    if (![reader canAddOutput:output]) {
        AudioConverterDispose(converter);
        cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                        "AVFoundation could not decode this audio format");
        return -1;
    }
    [reader addOutput:output];
    if (![reader startReading]) {
        AudioConverterDispose(converter);
        wemm_nserror(err, CWICK_ERR_PARSE,
                     "could not start the audio reader", reader.error);
        return -1;
    }

    enum { CONVERT_FRAMES = 16384 };
    float *scratch = malloc(CONVERT_FRAMES * sizeof(float));
    float *samples = NULL;
    int64_t count = 0, capacity = 0;
    wemm_audio_feed feed;
    memset(&feed, 0, sizeof(feed));
    feed.reader = reader;
    feed.output = output;
    feed.format = in;
    int rc = 0;
    if (!scratch) {
        cwick_error_set(err, CWICK_ERR_MEMORY,
                        "could not allocate the audio conversion buffer");
        rc = -1;
    }

    while (!rc) {
        UInt32 produced = CONVERT_FRAMES;
        AudioBufferList buffers;
        buffers.mNumberBuffers = 1;
        buffers.mBuffers[0].mNumberChannels = 1;
        buffers.mBuffers[0].mData = scratch;
        buffers.mBuffers[0].mDataByteSize = CONVERT_FRAMES * sizeof(float);
        os_rc = AudioConverterFillComplexBuffer(converter, wemm_audio_input,
                                                &feed, &produced, &buffers, NULL);
        if (os_rc != noErr) {
            cwick_error_set(err, CWICK_ERR_PARSE,
                            "AudioToolbox audio conversion failed (%d)", (int)os_rc);
            rc = -1;
            break;
        }
        if (!produced) {
            if (!feed.eof) {
                cwick_error_set(err, CWICK_ERR_STATE,
                                "audio conversion made no progress");
                rc = -1;
            }
            break;
        }
        for (UInt32 i = 0; i < produced; ++i) {
            if (!isfinite(scratch[i])) scratch[i] = 0.0f;
        }
        rc = wemm_append_pcm(&samples, &count, &capacity, scratch, produced, err);
    }
    if (feed.sample) CFRelease(feed.sample);
    free(scratch);
    AudioConverterDispose(converter);
    if (!rc && reader.status == AVAssetReaderStatusFailed) {
        wemm_nserror(err, CWICK_ERR_PARSE,
                     "audio reader failed", reader.error);
        rc = -1;
    }
    if (!rc && count == 0) {
        cwick_error_set(err, CWICK_ERR_PARSE, "the audio track decoded no samples");
        rc = -1;
    }
    if (rc) {
        [reader cancelReading];
        free(samples);
        return -1;
    }

    /* Codec priming/padding must not make PCM longer than the container. A
     * short track is zero-padded so video audio covers the reported duration. */
    double seconds = 0.0;
    if (wemm_asset_duration(asset, &seconds, err) != 0) {
        free(samples);
        return -1;
    }
    int64_t wanted = (int64_t)llround(seconds * WEMM_AUDIO_RATE);
    if (wanted < 0 || wanted > WEMM_MAX_AUDIO_SAMPLES) {
        free(samples);
        cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                        "decoded audio exceeds the sample budget");
        return -1;
    }
    if (count < wanted) {
        float *grown = realloc(samples, (size_t)wanted * sizeof(float));
        if (!grown && wanted) {
            free(samples);
            cwick_error_set(err, CWICK_ERR_MEMORY,
                            "could not pad the decoded audio");
            return -1;
        }
        samples = grown;
        memset(samples + count, 0, (size_t)(wanted - count) * sizeof(float));
    } else if (count > wanted) {
        float *trimmed = realloc(samples, (size_t)wanted * sizeof(float));
        if (trimmed || wanted == 0) samples = trimmed;
    }
    out->samples = samples;
    out->count = wanted;
    return 0;
}

int wemm_decode_audio(const uint8_t *data, size_t bytes, wemm_pcm *out,
                      cwick_error *err) {
    if (err) cwick_error_clear(err);
    if (out) memset(out, 0, sizeof(*out));
    if (!data || !bytes || !out || bytes > WEMM_MAX_INPUT_BYTES) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "audio data is empty, missing, or exceeds 64 MiB");
        return -1;
    }
    @autoreleasepool {
        wemm_pcm decoded = {0};
        int rc = -1;
        @try {
            WEMMMediaTempFile *temp __attribute__((objc_precise_lifetime)) = nil;
            AVURLAsset *asset = wemm_asset(data, bytes, &temp, err);
            if (!asset) return -1;
            double duration = 0.0;
            if (wemm_asset_duration(asset, &duration, err) == 0)
                rc = wemm_decode_asset_audio(asset, YES, &decoded, err);
        } @catch (NSException *exception) {
            cwick_error_set(err, CWICK_ERR_PARSE, "audio decode failed: %s",
                            exception.reason.UTF8String ?: "framework exception");
        }
        if (rc == 0) *out = decoded;
        else free(decoded.samples);
        return rc;
    }
}

@interface WEMMVideoSampleState : NSObject
@property(nonatomic) wemm_frame *frames;
@property(nonatomic) int frame_count;
@property(nonatomic) size_t total_pixels;
@property(nonatomic) BOOL failed;
@property(nonatomic) cwick_error error;
@end

@implementation WEMMVideoSampleState
@end

static int wemm_video_frame_count(double duration) {
    double sampled = floor(duration * WEMM_SAMPLE_RATE + 1e-9);
    if (sampled < WEMM_MIN_FRAMES) sampled = WEMM_MIN_FRAMES;
    if (sampled > WEMM_MAX_FRAMES) sampled = WEMM_MAX_FRAMES;
    int count = (int)sampled;
    count -= count % 2;
    if (count < WEMM_MIN_FRAMES) count = WEMM_MIN_FRAMES;
    return count;
}

static bool wemm_track_size_ok(AVAssetTrack *track) {
    CGSize size = track.naturalSize;
    CGAffineTransform transform = track.preferredTransform;
    double width = fabs(transform.a) * size.width + fabs(transform.c) * size.height;
    double height = fabs(transform.b) * size.width + fabs(transform.d) * size.height;
    if (!isfinite(width) || !isfinite(height) || width <= 0 || height <= 0 ||
        width > WEMM_MAX_FRAME_SIDE || height > WEMM_MAX_FRAME_SIDE ||
        width * height > WEMM_MAX_FRAME_PIXELS) return NO;
    for (id value in track.formatDescriptions) {
        CMVideoDimensions dims = CMVideoFormatDescriptionGetDimensions(
            (__bridge CMFormatDescriptionRef)value);
        if (dims.width <= 0 || dims.height <= 0 ||
            dims.width > WEMM_MAX_FRAME_SIDE || dims.height > WEMM_MAX_FRAME_SIDE ||
            (uint64_t)dims.width * dims.height > WEMM_MAX_FRAME_PIXELS) return NO;
    }
    return YES;
}

static int wemm_sample_video(AVAsset *asset, double duration,
                             wemm_decoded_video *out, int max_side,
                             int max_frames, cwick_error *err) {
    NSArray<AVAssetTrack *> *tracks = wemm_tracks(asset, AVMediaTypeVideo);
    AVAssetTrack *track = nil;
    for (AVAssetTrack *candidate in tracks) {
        if (candidate.isEnabled) {
            track = candidate;
            break;
        }
    }
    if (!track) {
        cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                        "the input contains no enabled video track");
        return -1;
    }
    if (!wemm_track_size_ok(track)) {
        cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                        "video exceeds the per-frame pixel budget");
        return -1;
    }

    CMTime start = track.timeRange.start;
    double track_seconds = CMTIME_IS_NUMERIC(track.timeRange.duration)
        ? CMTimeGetSeconds(track.timeRange.duration) : duration;
    if (!isfinite(track_seconds) || track_seconds <= 0.0) track_seconds = duration;
    int count = wemm_video_frame_count(track_seconds);
    if (max_frames > 0 && count > max_frames) {
        count = max_frames;
        if (count & 1) count--;
        if (count < 2) count = 2;
    }
    double source_fps = track.nominalFrameRate;
    if (!isfinite(source_fps) || source_fps <= 0.0) source_fps = 30.0;
    int64_t total_frames = (int64_t)llround(track_seconds * source_fps);
    if (total_frames < 1) total_frames = 1;
    out->frames = calloc((size_t)count, sizeof(wemm_frame));
    out->frame_indices = calloc((size_t)count, sizeof(int64_t));
    out->frame_count = count;
    out->total_frames = total_frames;
    out->source_fps = source_fps;
    if (!out->frames || !out->frame_indices) {
        cwick_error_set(err, CWICK_ERR_MEMORY,
                        "could not allocate the video frame table");
        return -1;
    }
    AVAssetImageGenerator *generator =
        [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
    generator.appliesPreferredTrackTransform = YES;
    generator.apertureMode = AVAssetImageGeneratorApertureModeProductionAperture;
    /* A caller that only needs small frames (a 448px vision grid) asks the
     * decoder to scale instead of paying 1080p RGB for every frame. */
    generator.maximumSize = max_side > 0
        ? CGSizeMake((CGFloat)max_side, (CGFloat)max_side) : CGSizeZero;
    generator.requestedTimeToleranceBefore = kCMTimeZero;
    generator.requestedTimeToleranceAfter = kCMTimeZero;

    NSMutableArray<NSValue *> *times = [NSMutableArray arrayWithCapacity:(NSUInteger)count];
    NSMutableDictionary<NSValue *, NSNumber *> *indices =
        [NSMutableDictionary dictionaryWithCapacity:(NSUInteger)count];
    double base = CMTIME_IS_NUMERIC(start) ? CMTimeGetSeconds(start) : 0.0;
    for (int i = 0; i < count; ++i) {
        int64_t index = count > 1
            ? (int64_t)floor((double)i * (double)(total_frames - 1) /
                             (double)(count - 1) + 1e-9)
            : 0;
        out->frame_indices[i] = index;
        double seconds = base + (double)index / source_fps;
        CMTime time = CMTimeMakeWithSeconds(seconds, 1000000);
        NSValue *value = [NSValue valueWithCMTime:time];
        times[i] = value;
        indices[value] = @(i);
    }

    WEMMVideoSampleState *state = [WEMMVideoSampleState new];
    state.frames = out->frames;
    state.frame_count = count;
    /* Small batches retain at most four decoded CGImages at once. The RGB
     * budget is enforced separately as callbacks are consumed. */
    for (int first = 0; first < count && !state.failed; first += WEMM_VIDEO_BATCH) {
        int last = MIN(first + WEMM_VIDEO_BATCH, count);
        dispatch_group_t group = dispatch_group_create();
        for (int i = first; i < last; ++i) dispatch_group_enter(group);
        NSArray<NSValue *> *batch = [times subarrayWithRange:
            NSMakeRange((NSUInteger)first, (NSUInteger)(last - first))];
        [generator generateCGImagesAsynchronouslyForTimes:batch
            completionHandler:^(CMTime requested, CGImageRef image, CMTime actual,
                                AVAssetImageGeneratorResult result, NSError *error) {
                @synchronized(state) {
                    cwick_error frame_error;
                    memset(&frame_error, 0, sizeof(frame_error));
                    size_t frame_pixels = state.total_pixels;
                    @try {
                        NSNumber *index = indices[[NSValue valueWithCMTime:requested]];
                        if (!index || result != AVAssetImageGeneratorSucceeded || !image) {
                            if (!state.failed) {
                                state.failed = YES;
                                wemm_nserror(&frame_error, CWICK_ERR_PARSE,
                                             "could not decode a video frame", error);
                                state.error = frame_error;
                            }
                        } else if (!state.failed) {
                            int i = index.intValue;
                            if (wemm_rgb_image(image, CMTimeGetSeconds(actual),
                                               &state.frames[i], WEMM_MAX_FRAME_PIXELS,
                                               &frame_pixels, &frame_error) != 0) {
                                state.failed = YES;
                                state.error = frame_error;
                            }
                        }
                    } @catch (NSException *exception) {
                        if (!state.failed) {
                            state.failed = YES;
                            cwick_error_set(&frame_error, CWICK_ERR_STATE,
                                            "video frame conversion failed: %s",
                                            exception.reason.UTF8String ?: "framework exception");
                            state.error = frame_error;
                        }
                    }
                    state.total_pixels = frame_pixels;
                }
                dispatch_group_leave(group);
            }];
        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    }
    if (state.failed) {
        if (err) *err = state.error;
        return -1;
    }
    return 0;
}

static int wemm_decode_video_ex(const uint8_t *data, size_t bytes,
                                wemm_decoded_video *out, int max_side,
                                int max_frames, cwick_error *err) {
    if (err) cwick_error_clear(err);
    if (out) memset(out, 0, sizeof(*out));
    if (!data || !bytes || !out || bytes > WEMM_MAX_INPUT_BYTES) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "video data is empty, missing, or exceeds 64 MiB");
        return -1;
    }
    @autoreleasepool {
        wemm_decoded_video decoded = {0};
        int rc = -1;
        @try {
            WEMMMediaTempFile *temp __attribute__((objc_precise_lifetime)) = nil;
            AVURLAsset *asset = wemm_asset(data, bytes, &temp, err);
            if (!asset) return -1;
            double duration = 0.0;
            if (wemm_asset_duration(asset, &duration, err) == 0) {
                decoded.audio.sample_rate = WEMM_AUDIO_RATE;
                decoded.duration_sec = duration;
                if (wemm_sample_video(asset, duration, &decoded, max_side,
                                      max_frames, err) == 0)
                    rc = wemm_decode_asset_audio(asset, NO, &decoded.audio, err);
            }
        } @catch (NSException *exception) {
            cwick_error_set(err, CWICK_ERR_PARSE, "video decode failed: %s",
                            exception.reason.UTF8String ?: "framework exception");
        }
        if (rc == 0) *out = decoded;
        else wemm_decoded_video_free(&decoded);
        return rc;
    }
}

int wemm_decode_video(const uint8_t *data, size_t bytes, wemm_decoded_video *out,
                      cwick_error *err) {
    return wemm_decode_video_ex(data, bytes, out, 0, 0, err);
}

int wemm_decode_video_scaled(const uint8_t *data, size_t bytes,
                             wemm_decoded_video *out, int max_side,
                             int max_frames, cwick_error *err) {
    return wemm_decode_video_ex(data, bytes, out, max_side, max_frames, err);
}

void wemm_decoded_video_free(wemm_decoded_video *video) {
    if (!video) return;
    if (video->frames) {
        for (int i = 0; i < video->frame_count; ++i) free(video->frames[i].rgb);
    }
    free(video->frames);
    free(video->frame_indices);
    free(video->audio.samples);
    memset(video, 0, sizeof(*video));
}

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "cwick.h"
#include "ace_lm.h"
#include "ace_dit.h"
#include "ace_decoder.h"
#include "q35.h"

static void write_wav(const char*path,const float*pcm,int64_t samples){
    FILE*f=fopen(path,"wb"); if(!f)return;
    int32_t datasz=(int32_t)(samples*2*2); int32_t riff=36+datasz;
    int16_t ch=2, bps=16; int32_t sr=48000, br=sr*4, ba=4; int16_t fmt=1;
    fwrite("RIFF",1,4,f); fwrite(&riff,4,1,f); fwrite("WAVEfmt ",1,8,f);
    int32_t fl=16; fwrite(&fl,4,1,f); fwrite(&fmt,2,1,f); fwrite(&ch,2,1,f);
    fwrite(&sr,4,1,f); fwrite(&br,4,1,f); fwrite(&ba,2,1,f); fwrite(&bps,2,1,f);
    fwrite("data",1,4,f); fwrite(&datasz,4,1,f);
    float peak=0; for(int64_t i=0;i<samples*2;i++){float a=fabsf(pcm[i]); if(a>peak)peak=a;} float g=peak>1e-6f?0.9f/peak:1.0f; const float knee=0.7f;
    for(int64_t i=0;i<samples*2;i++){ float v=pcm[i]*g,av=fabsf(v); if(av>knee) v=copysignf(knee+(0.98f-knee)*tanhf((av-knee)/(0.98f-knee)),v); int16_t s=(int16_t)lrintf(v*32767); fwrite(&s,2,1,f);} 
    fclose(f);
}
int main(int argc,char**argv){
    const char*root=argc>1?argv[1]:"models/ACE-Music/ACE-Music-V1-Flash";
    const char*caption=argc>5?argv[5]:"instrumental piano trio, calm, warm";
    const char*lyrics="[Instrumental]";
    int cap=argc>2?atoi(argv[2]):64;
    int steps=argc>3?atoi(argv[3]):8;
    int seconds=argc>4?atoi(argv[4]):10;
    cwick_error err={0};
    char lm[1200],dit[1200],dec[1200];
    snprintf(lm,sizeof lm,"%s/lm",root); snprintf(dit,sizeof dit,"%s/dit",root); snprintf(dec,sizeof dec,"%s/decoder",root);
    ace_lm*l=ace_lm_open(lm,8192,&err); if(!l){printf("LM fail %s\n",err.message);return 1;}
    ace_lm_result res;
    if(!ace_lm_generate(l,caption,lyrics,seconds,42,cap,&res,&err)){printf("gen fail %s\n",err.message);return 1;}
    fprintf(stderr,"music tokens=%lld\n",(long long)res.music_count);
    { FILE*tf=fopen("/tmp/tokens.bin","wb"); if(tf){fwrite(res.music,4,(size_t)res.music_count,tf);fclose(tf);} FILE*mf=fopen("/tmp/meta.txt","w"); if(mf){fprintf(mf,"%s\n%d\n%s\n",caption,seconds,lyrics);fclose(mf);} }
    ace_dit*d=ace_dit_open(dit,&err); if(!d){printf("DiT fail %s\n",err.message);return 1;}
    /* encode caption/lyrics via q35 causal encoders */
    char cfg[1300]; snprintf(cfg,sizeof cfg,"%s/config.json",dit);
    q35_model ep, el; memset(&ep,0,sizeof ep); memset(&el,0,sizeof el);
    if(q35_model_open_enc(&ep,dit,cfg,"text_tower","prompt_encoder.transformer","prompt_encoder",2048,&err)!=0){printf("enc p %s\n",err.message);return 1;}
    if(q35_model_open_enc(&el,dit,cfg,"text_tower","lyrics_encoder.transformer","lyrics_encoder",2048,&err)!=0){printf("enc l %s\n",err.message);return 1;}
    uint32_t*pid=NULL,*lid=NULL; int64_t pn=0,ln=0;
    ace_dit_tokenize(d,caption,&pid,&pn,&err);
    ace_dit_tokenize(d,lyrics,&lid,&ln,&err);
    int H=ace_dit_tower_dim(d);
    float*prom=malloc((size_t)pn*H*4),*lric=malloc((size_t)ln*H*4);
    q35_model_encoder_forward(&ep,(const int32_t*)pid,(int)pn,prom,&err);
    q35_model_encoder_forward(&el,(const int32_t*)lid,(int)ln,lric,&err);
    int F=(int)res.music_count; if(F<=0){printf("no music\n");return 1;}
    float*lat=malloc((size_t)F*128*4);
    struct timespec _a,_b; clock_gettime(CLOCK_MONOTONIC,&_a);
    if(ace_dit_generate_latents(d,res.music,F,0.0f,prom,(int)pn,lric,(int)ln,steps,42,lat)!=0){printf("flow fail\n");return 1;}
    clock_gettime(CLOCK_MONOTONIC,&_b); fprintf(stderr,"DIT %.1fs\n",(_b.tv_sec-_a.tv_sec)+(_b.tv_nsec-_a.tv_nsec)/1e9); clock_gettime(CLOCK_MONOTONIC,&_a);
    double e=0; for(int i=0;i<F*128;i++)e+=lat[i]*lat[i];
    fprintf(stderr,"latents %dx128, energy %.3f\n",F,e);
    ace_decoder*dc=NULL;
    if(!ace_decoder_open(&dc,dec,&err)){printf("dec fail %s\n",err.message);return 1;}
    float*pcm=NULL; int64_t samples=0;
    if(!ace_decoder_decode(dc,lat,F,&pcm,&samples,NULL,NULL,&err)){printf("decode fail %s\n",err.message);return 1;}
    clock_gettime(CLOCK_MONOTONIC,&_b); fprintf(stderr,"DEC %.1fs\n",(_b.tv_sec-_a.tv_sec)+(_b.tv_nsec-_a.tv_nsec)/1e9);
    write_wav("/tmp/ace_song.wav",pcm,samples);
    fprintf(stderr,"wrote /tmp/ace_song.wav samples=%lld (%.1fs)\n",(long long)samples,(double)samples/48000.0);
    return 0;
}

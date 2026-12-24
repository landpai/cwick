#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "cwick.h"
#include "ace_decoder.h"
static void wav(const char*p,const float*pcm,int64_t n){FILE*f=fopen(p,"wb");int32_t ds=(int32_t)(n*4),r=36+ds;fwrite("RIFF",1,4,f);fwrite(&r,4,1,f);fwrite("WAVEfmt ",1,8,f);int32_t fl=16;fwrite(&fl,4,1,f);int16_t fmt=1,ch=2,bps=16;int32_t sr=48000,br=sr*4,ba=4;fwrite(&fmt,2,1,f);fwrite(&ch,2,1,f);fwrite(&sr,4,1,f);fwrite(&br,4,1,f);fwrite(&ba,2,1,f);fwrite(&bps,2,1,f);fwrite("data",1,4,f);fwrite(&ds,4,1,f);float pk=0;for(int64_t i=0;i<n*2;i++){float a=fabsf(pcm[i]);if(a>pk)pk=a;}float g=pk>1e-6f?0.9f/pk:1;const float knee=0.7f;for(int64_t i=0;i<n*2;i++){float v=pcm[i]*g,av=fabsf(v);if(av>knee)v=copysignf(knee+(0.98f-knee)*tanhf((av-knee)/(0.98f-knee)),v);int16_t s=(int16_t)lrintf(v*32767);fwrite(&s,2,1,f);}fclose(f);}
int main(int argc,char**argv){
    const char*dec=argc>1?argv[1]:"models/ACE-Music/ACE-Music-V1-Flash/decoder";
    const char*latf=argc>2?argv[2]:"/tmp/lat_torch.f32";
    const char*tokf=argc>3?argv[3]:"/tmp/tokens.bin";
    FILE*tf=fopen(tokf,"rb"); if(!tf){printf("no tokens\n");return 1;} fseek(tf,0,SEEK_END); long tb=ftell(tf); fseek(tf,0,SEEK_SET); int F=(int)(tb/4); fclose(tf);
    float*lat=malloc((size_t)F*128*4); FILE*lf=fopen(latf,"rb"); if(!lf||fread(lat,4,(size_t)F*128,lf)!=(size_t)F*128){printf("lat size\n");return 1;} fclose(lf);
    cwick_error err={0}; ace_decoder*d=NULL; if(!ace_decoder_open(&d,dec,&err)){printf("dec %s\n",err.message);return 1;}
    float*pcm=NULL; int64_t samples=0; if(!ace_decoder_decode(d,lat,F,&pcm,&samples,NULL,NULL,&err)){printf("decode %s\n",err.message);return 1;}
    wav("/tmp/ace_song.wav",pcm,samples); printf("decoded %d frames -> %.1fs\n",F,(double)samples/48000.0); return 0;
}

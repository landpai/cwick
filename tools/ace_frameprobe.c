#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ace_dit.h"
#include "cwick.h"
int main(int argc,char**argv){
    const char*dit=argc>1?argv[1]:"models/ACE-Music/ACE-Music-V1-Flash/dit";
    cwick_error err={0}; ace_dit*d=ace_dit_open(dit,&err);
    if(!d){printf("open FAILED: %s\n",err.message);return 1;}
    int F=8; int H=2048;
    float*val=malloc(F*128*4),*src=malloc(F*128*4),*out=malloc(F*H*4);
    int32_t mask[8],codes[8];
    for(int i=0;i<F*128;i++){ unsigned w=(unsigned)i*2654435761u; val[i]=((float)((w>>9)&0x3ff)/1023.0f-0.5f)*0.3f;
        unsigned w2=w*1664525u+1013904223u; src[i]=((float)((w2>>9)&0x3ff)/1023.0f-0.5f)*0.3f; }
    for(int t=0;t<F;t++){ mask[t]=(t<6)?1:0; codes[t]=(t*137+5)%32768; }
    if(ace_dit_audio_frames(d,val,src,mask,(const int32_t*)codes,F,out)!=0){printf("frames FAILED\n");return 1;}
    printf("frames[0][0..3]=%.6f %.6f %.6f %.6f\n",out[0],out[1],out[2],out[3]);
    FILE*f=fopen("/tmp/frames_c.f32","wb"); if(f){fwrite(out,4,(size_t)F*H,f);fclose(f);}
    free(val);free(src);free(out); ace_dit_close(d); return 0;
}

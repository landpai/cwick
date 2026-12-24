#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ace_dit.h"
#include "cwick.h"
int main(int argc,char**argv){
    const char*dit=argc>1?argv[1]:"models/ACE-Music/ACE-Music-V1-Flash/dit";
    int F=8,Np=3,Nl=4;
    cwick_error err={0}; ace_dit*d=ace_dit_open(dit,&err);
    if(!d){printf("open FAILED: %s\n",err.message);return 1;}
    float*val=malloc(F*128*4),*src=malloc(F*128*4),*pr=malloc(Np*1024*4),*ly=malloc(Nl*1024*4),*out=malloc(F*128*4);
    int32_t mask[8],codes[8]; float tval=0.3f;
    FILE*f;
    #define RD(buf,n,file) do{ f=fopen(file,"rb"); if(!f){printf("missing %s\n",file);return 1;} fread(buf,4,n,f); fclose(f);}while(0)
    RD(val,F*128,"/tmp/in_value.bin"); RD(src,F*128,"/tmp/in_source.bin");
    RD(pr,Np*1024,"/tmp/in_prompt.bin"); RD(ly,Nl*1024,"/tmp/in_lyric.bin");
    f=fopen("/tmp/in_mask.bin","rb"); fread(mask,4,F,f); fclose(f);
    f=fopen("/tmp/in_codes.bin","rb"); fread(codes,4,F,f); fclose(f);
    f=fopen("/tmp/in_time.bin","rb"); fread(&tval,4,1,f); fclose(f);
    if(ace_dit_velocity(d,val,src,mask,codes,F,tval,pr,Np,ly,Nl,out)!=0){printf("vel FAILED\n");return 1;}
    printf("vel[0][0..3]=%.6f %.6f %.6f %.6f\n",out[0],out[1],out[2],out[3]);
    f=fopen("/tmp/vel_c.f32","wb"); fwrite(out,4,(size_t)F*128,f); fclose(f);
    free(val);free(src);free(pr);free(ly);free(out); ace_dit_close(d); return 0;
}

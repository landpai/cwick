#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "q35.h"
#include "cwick.h"
int main(int argc,char**argv){
    const char*dit=argc>1?argv[1]:"models/ACE-Music/ACE-Music-V1-Flash/dit";
    char cfg[1200]; snprintf(cfg,sizeof cfg,"%s/config.json",dit);
    q35_model m; cwick_error err={0};
    if(q35_model_open_enc(&m,dit,cfg,"text_tower","prompt_encoder.transformer","prompt_encoder",2048,&err)!=0){
        printf("open FAILED: %s\n",err.message); return 1; }
    int32_t base[]={64130,278,25439,32837,11,18717,11,7948};
    int n=argc>2?atoi(argv[2]):8;
    int32_t*ids=malloc((size_t)n*sizeof(int32_t));
    for(int i=0;i<n;i++)ids[i]=base[i&7];
    int D=m.cfg.dim; float*hid=malloc((size_t)n*D*4);
    printf("encoder forward n=%d D=%d max_seq=%d\n",n,D,m.cfg.max_seq_len);
    if(q35_model_encoder_forward(&m,ids,n,hid,&err)!=0){printf("fwd FAILED: %s\n",err.message);return 1;}
    printf("last row first4: %.6f %.6f %.6f %.6f\n",hid[(n-1)*D+0],hid[(n-1)*D+1],hid[(n-1)*D+2],hid[(n-1)*D+3]);
    FILE*f=fopen("/tmp/enc_ref.f32","rb");
    if(f){ float*ref=malloc((size_t)n*D*4); fread(ref,4,(size_t)n*D,f); fclose(f);
        double md=0; for(int i=0;i<n*D;i++){double d=fabs((double)hid[i]-ref[i]); if(d>md)md=d;}
        printf("max abs diff vs torch: %.6g\n",md); free(ref);
    }
    free(hid); q35_model_close(&m); return 0;
}

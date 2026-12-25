#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "weights.h"
typedef struct {float x[96][15],f[96][5],w[24][8],cap;} Packet;
_Static_assert(sizeof(Packet)==8452,"packet layout");
typedef struct {float a[24][28],r[16],p[96][6];} PG;
typedef union {PG pg;float g[96][16];} Features;
static Features F;
static float sat(float x,float a,float b){return fminf(b,fmaxf(x,a));}
static float sig(float x){return 1.f/(1.f+expf(-x));}
static float sw(float x){return x*sig(x);}
static void lin(float*y,const float*x,const float*w,const float*b,int n,int m){
 for(int i=0;i<m;i++){float t=0;for(int j=0;j<n;j++)t+=*w++*x[j];y[i]=t+b[i];}
}
#define LIN(y,x,p,n,m) lin(y,x,p##_weight,p##_bias,n,m)
static void soft(float*x,int n){
 float mx=x[0],sum=0;for(int i=1;i<n;i++)mx=fmaxf(mx,x[i]);
 for(int i=0;i<n;i++){x[i]=expf(x[i]-mx);sum+=x[i];}
 for(int i=0;i<n;i++)x[i]/=sum;
}
static void prepare(const Packet*q,int gru){
 if(gru){
  for(int j=0;j<96;j++){
   float *z=F.g[j];memcpy(z,q->f[j],20);float sum=0;
   for(int l=0;l<8;l++){z[l+5]=fmaxf(q->w[j/4][l],0)/1000;sum+=z[l+5];}
   int t=j+7;int ok=t<96&&q->x[t][5]>.5f;z[13]=ok?q->x[t][0]:sum/8;z[14]=ok;z[15]=log1pf(q->cap)/8;
  }return;
 }
 float (*a)[28]=F.pg.a,*r=F.pg.r,(*p)[6]=F.pg.p;
 memset(r,0,16*sizeof(float));float e=0,d=0,pc=0,v=0;
 for(int j=0;j<96;j++){
  const float*x=q->x[j];if(x[14]<=.1f)continue;
  if(x[5]>.5f){r[14]++;r[2]=fmaxf(r[2],x[0]);pc+=x[0]*x[14];v+=x[14]*x[14];
   if(x[6]>.5f&&x[1]>.09f){e+=x[0]*x[1];d+=x[1]*x[1];}}
  if(x[6]>.5f){r[15]++;r[3]=fmaxf(r[3],x[1]);}
 }
 r[0]=sat((e+.96f)/(d+1.2f),0,1.6f);r[1]=sat((pc+.6f)/(v+1),.08f,1.4f);r[14]/=96;r[15]/=96;
 const int ch[]={0,0,0,1,1,1,2,2,3,4},len[]={8,24,96,8,24,96,24,96,24,96};
 for(int l=0;l<10;l++){int k=ch[l],n=0;float sum=0;for(int j=96-len[l];j<96;j++){
  const float*x=q->x[j];if(x[14]>.1f&&x[k+5]>.5f){sum+=x[k];n++;}}
  r[l+4]=n?sum/n:0;
 }
 for(int j=0;j<96;j++){
  int t=j+7;const float*x=q->x[t<96?t:95];int ok=t<96&&x[5]>.5f,b=t<96&&x[6]>.5f;
  p[j][0]=ok?x[0]:q->f[j][4]*r[1];p[j][1]=b?x[1]:0;p[j][2]=t<96&&x[7]>.5f?x[2]:0;
  p[j][3]=ok;p[j][4]=b;p[j][5]=j?p[j][0]-p[j-1][0]:0;
 }
 for(int h=0;h<24;h++){
  float sum=0,mn=2,mx=0,mean=0;
  for(int k=0;k<4;k++){float s=q->f[h*4+k][4];sum+=s;mn=fminf(mn,s);mx=fmaxf(mx,s);}
  a[h][24]=sum/4;a[h][25]=mx-mn;
  for(int k=0;k<8;k++){float t=fmaxf(q->w[h][k],0)/1000;mean+=t;a[h][k]=sat(t/fmaxf(sum/4,.1f),0,1.6f);}a[h][27]=mean/8;
 }
 for(int h=0;h<24;h++){
  int i=h==23?22:h;a[h][26]=a[i+1][24]-a[i][24];
  for(int k=0;k<8;k++){a[h][8+k]=a[h?h-1:h][k]-a[h][k];a[h][16+k]=a[h<23?h+1:h][k]-a[h][k];}
 }
}
static void conv(float out[24][8],float in[24][8],const float*w,const float*b,int dil){
 for(int h=0;h<24;h++)for(int j=0;j<8;j++){
  float sum=0;for(int i=0;i<8;i++)for(int k=0;k<3;k++){int r=h+(k-1)*dil;if(r>=0&&r<24)sum+=in[r][i]*w[j*24+i*3+k];}
  out[h][j]=in[h][j]+sw(sum+b[j]);
 }
}
static void pg(const Packet*q,float*y){
 PG*t=&F.pg;float a[24][8],b[24][8],u[8],v[8];
 LIN(u,t->r,state_0,16,8);for(int i=0;i<8;i++)u[i]=sw(u[i]);LIN(v,u,state_2,8,8);
 for(int h=0;h<24;h++){LIN(a[h],t->a[h],obs,28,8);for(int i=0;i<8;i++)a[h][i]=sw(a[h][i]+v[i]);}
 conv(b,a,t1_weight,t1_bias,1);conv(a,b,t2_weight,t2_bias,3);
 for(int h=0;h<24;h++){
  float w[24],eff=0;LIN(w,a[h],flow,8,24);soft(w,24);
  for(int k=0;k<24;k++)eff+=w[k]*(t->a[h][k]+(k<8?0:t->a[h][k%8]));
  for(int j=h*4;j<h*4+4;j++){
   float s=q->f[j][4],z[22],o[4];
   memcpy(z,a[h],32);memcpy(z+8,q->f[j],20);memcpy(z+13,t->p[j],24);z[19]=s*eff*t->r[0];z[20]=s*t->r[1];z[21]=t->p[j][0];
   LIN(u,z,quarter_0,22,8);for(int i=0;i<8;i++)u[i]=sw(u[i]);
   LIN(v,u,quarter_2,8,8);for(int i=0;i<8;i++)v[i]=sw(v[i]);
   LIN(o,v,quarter_4,8,4);soft(o,3);
   float m=o[0]*z[19]+o[1]*z[20]+o[2]*z[21];
   y[j]=s>0?sat(m+.65f*sqrtf(fmaxf(s,1e-6f))*tanhf(o[3]),0,1.05f):0;
  }
 }
}
static void cell(float*h,const float*x,int n,const float*w,const float*v,const float*b,const float*c){
 float a[72],d[72];lin(a,x,w,b,n,72);lin(d,h,v,c,24,72);
 for(int i=0;i<24;i++){
  float r=sig(a[i]+d[i]),z=sig(a[i+24]+d[i+24]),u=tanhf(a[i+48]+r*d[i+48]);h[i]=u+z*(h[i]-u);
 }
}
#define CELL(h,x,n,p) cell(h,x,n,p##_weight_ih_l0,p##_weight_hh_l0,p##_bias_ih_l0,p##_bias_hh_l0)
static void gru(const Packet*q,float*y){
 float h[40]={0},a[24],o;
 for(int j=0;j<96;j++)CELL(h,q->x[j],15,enc);
 for(int j=0;j<96;j++){
  float*x=F.g[j];CELL(h,x,16,dec);memcpy(h+24,x,64);LIN(a,h,head_0,40,24);
  for(int i=0;i<24;i++){a[i]=sw(a[i]);} LIN(&o,a,head_2,24,1);
  float sum=0;for(int i=5;i<13;i++)sum+=x[i];
  y[j]=x[4]>0?sat(o+.4f*x[13]+.5f*sum/8,0,1.05f):0;
 }
}
static void evaluate(const Packet*q,int k,float*y){if(k)gru(q,y);else pg(q,y);}
#ifndef ESP_PLATFORM
int main(void){
 static Packet q;float y[96];FILE*f=fopen("main/packets.bin","rb"),*o=fopen("host.bin","wb");if(!f||!o)return 1;
 for(int i=0;i<200;i++){if(fread(&q,sizeof q,1,f)!=1)return 2;for(int k=0;k<2;k++){prepare(&q,k);evaluate(&q,k,y);if(fwrite(y,sizeof y,1,o)!=1)return 3;}}
 return fclose(o);
}
#else
#include "run.h"
#endif



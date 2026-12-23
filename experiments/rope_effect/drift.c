// Largest table error for real models' settings, high positions sampled densely. Llama 3's freq_factors are 1 or more, and 1 for the fast pairs that drift.
#include <math.h>
#include <stdio.h>
int main(void){struct{const char*m;int n;double b;int top;}c[]={{"Llama 3.2 1B (dim 64, 500000)",64,500000,131072},{"Llama 3 8B (dim 128, 500000)",128,500000,131072},{"dim 128, 10000",128,10000,131072},{"Llama 2 7B at its 4096",128,10000,4096},{"Llama 3 8B at 32768",128,500000,32768}};
for(int i=0;i<5;i++){float s=powf((float)c[i].b,-2.0f/c[i].n);double w=0,d=0;for(int p=0;p<c[i].top;p++){float t=p;for(int k=0;k<c[i].n/2;k++){double f=pow(c[i].b,-2.0*k/c[i].n),h=p*f;w=fmax(w,fmax(fabs(cosf(t)-cos(h)),fabs(sinf(t)-sin(h))));float g=p*(float)f;d=fmax(d,fmax(fabs(cosf(g)-cos(h)),fabs(sinf(g)-sin(h))));t*=s;}}
printf("%-32s repeated product %.2e   direct f32 %.2e\n",c[i].m,w,d);}}

#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double re(int j) { return sin(.37*j)+.013*j; }
static double im(int j) { return cos(.23*j)-.017*j; }
int main(void) {
    int n=8; double worst=0; const double tau=6.283185307179586476925286766559;
    fftw_complex *a=fftw_malloc(24*sizeof(*a)),*b=fftw_malloc(24*sizeof(*b));
    fftw_plan p=fftw_plan_many_dft(1,&n,3,a,0,1,n,b,0,1,n,FFTW_FORWARD,FFTW_MEASURE);
    if (!a || !b || !p) return 2;
    for (int j=0;j<24;j++) {a[j][0]=re(j);a[j][1]=im(j);}
    fftw_execute_dft(p,a,b);
    for (int t=0;t<3;t++) for (int k=0;k<8;k++) {
        double xr=0,xi=0;
        for (int j=0;j<8;j++) {double z=-tau*k*j/8;
            xr+=re(t*8+j)*cos(z)-im(t*8+j)*sin(z);
            xi+=re(t*8+j)*sin(z)+im(t*8+j)*cos(z);}
        worst=fmax(worst,fabs(xr-b[t*8+k][0]));worst=fmax(worst,fabs(xi-b[t*8+k][1]));
    }
    fftw_destroy_plan(p);
    p=fftw_plan_dft_3d(2,3,4,a,b,FFTW_FORWARD,FFTW_MEASURE);
    if (!p) return 3;
    for (int j=0;j<24;j++) {a[j][0]=re(j);a[j][1]=im(j);}
    fftw_execute_dft(p,a,b);
    for (int k0=0;k0<2;k0++) for (int k1=0;k1<3;k1++) for (int k2=0;k2<4;k2++) {
        double xr=0,xi=0;
        for (int j0=0;j0<2;j0++) for (int j1=0;j1<3;j1++) for (int j2=0;j2<4;j2++) {
            int j=(j0*3+j1)*4+j2;double z=-tau*(k0*j0/2.+k1*j1/3.+k2*j2/4.);
            xr+=re(j)*cos(z)-im(j)*sin(z);xi+=re(j)*sin(z)+im(j)*cos(z);}
        int k=(k0*3+k1)*4+k2;
        worst=fmax(worst,fabs(xr-b[k][0]));worst=fmax(worst,fabs(xi-b[k][1]));
    }
    fftw_destroy_plan(p);fftw_free(a);fftw_free(b);
    printf("{\"maximum_component_error\":%.17g,\"complex_components\":96}\n",worst);
    return worst<1e-11?0:4;
}

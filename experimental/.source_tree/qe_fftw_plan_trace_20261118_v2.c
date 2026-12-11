/* Diagnostic-only interposition: trace native plans or request FFTW_ESTIMATE.
 * No transform data, dimensions, precision, solver, or thresholds are changed.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fftw3.h>

static _Thread_local int plan_depth = 0;

static unsigned effective_flags(unsigned flags) {
    const char *mode = getenv("ATOMLENS_FFTW_MODE");
    if (!mode || (strcmp(mode,"trace") && strcmp(mode,"estimate"))) abort();
    if (!strcmp(mode,"trace")) return flags;
    /* Only the observed native MEASURE=0 interface is eligible for this probe. */
    if (flags != FFTW_MEASURE) abort();
    return FFTW_ESTIMATE;
}

static void quoted(FILE *f, const char *s) {
    fputc('"',f);
    for (;*s;s++) {
        if (*s=='"' || *s=='\\') {fputc('\\',f);fputc(*s,f);}
        else if (*s=='\n') fputs("\\n",f);
        else if (*s=='\r') fputs("\\r",f);
        else if (*s=='\t') fputs("\\t",f);
        else if ((unsigned char)*s<32) fprintf(f,"\\u%04x",(unsigned char)*s);
        else fputc(*s,f);
    }
    fputc('"',f);
}

static void record(const char *kind, fftw_plan p, int rank, const int *n, int howmany,
                   int istride, int idist, int ostride, int odist, int sign,
                   unsigned original, unsigned used, void *in, void *out) {
    const char *path=getenv("ATOMLENS_FFTW_LOG");
    char *(*sprint)(const fftw_plan)=dlsym(RTLD_NEXT,"fftw_sprint_plan");
    void (*release)(void *)=dlsym(RTLD_NEXT,"fftw_free");
    if (!path || !p || !sprint || !release) abort();
    char *plan=sprint(p);
    FILE *f=fopen(path,"a");
    if (!f || !plan) abort();
    fprintf(f,"{\"kind\":\"%s\",\"dimensions\":[",kind);
    for (int k=0;k<rank;k++) fprintf(f,"%s%d",k?",":"",n[k]);
    fprintf(f,"],\"howmany\":%d,\"istride\":%d,\"idist\":%d,\"ostride\":%d,\"odist\":%d,\"sign\":%d,\"original_flags\":%u,\"used_flags\":%u,\"inplace\":%s,\"in_alignment_mod64\":%lu,\"out_alignment_mod64\":%lu,\"plan\":",
            howmany,istride,idist,ostride,odist,sign,original,used,in==out?"true":"false",
            (unsigned long)((uintptr_t)in%64),(unsigned long)((uintptr_t)out%64));
    quoted(f,plan);fputs("}\n",f);fclose(f);release(plan);
}

fftw_plan fftw_plan_many_dft(int rank,const int *n,int howmany,fftw_complex *in,
        const int *inembed,int istride,int idist,fftw_complex *out,const int *onembed,
        int ostride,int odist,int sign,unsigned flags) {
    typedef fftw_plan (*function)(int,const int *,int,fftw_complex *,const int *,int,int,
                                 fftw_complex *,const int *,int,int,int,unsigned);
    function real=dlsym(RTLD_NEXT,"fftw_plan_many_dft");if (!real) abort();
    if (plan_depth) return real(rank,n,howmany,in,inembed,istride,idist,out,onembed,ostride,odist,sign,flags);
    unsigned used=effective_flags(flags);
    plan_depth++;
    fftw_plan p=real(rank,n,howmany,in,inembed,istride,idist,out,onembed,ostride,odist,sign,used);
    plan_depth--;
    record("many",p,rank,n,howmany,istride,idist,ostride,odist,sign,flags,used,in,out);
    return p;
}

fftw_plan fftw_plan_dft_3d(int n0,int n1,int n2,fftw_complex *in,fftw_complex *out,int sign,unsigned flags) {
    typedef fftw_plan (*function)(int,int,int,fftw_complex *,fftw_complex *,int,unsigned);
    function real=dlsym(RTLD_NEXT,"fftw_plan_dft_3d");if (!real) abort();
    if (plan_depth) return real(n0,n1,n2,in,out,sign,flags);
    unsigned used=effective_flags(flags);int n[3]={n0,n1,n2};
    plan_depth++;
    fftw_plan p=real(n0,n1,n2,in,out,sign,used);
    plan_depth--;
    record("3d",p,3,n,1,1,n0*n1*n2,1,n0*n1*n2,sign,flags,used,in,out);
    return p;
}

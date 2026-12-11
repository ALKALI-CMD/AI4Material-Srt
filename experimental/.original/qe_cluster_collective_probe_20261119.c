/* Bounded MPI communication check: no QE calculations or model evaluation. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>

int main(int argc, char **argv) {
    int rank, size, sum, value, errors=0, total_errors=0, len=0;
    char host[MPI_MAX_PROCESSOR_NAME+1];
    const int count=131072, rounds=16;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size!=2) { MPI_Abort(MPI_COMM_WORLD, 21); return 21; }
    MPI_Get_processor_name(host, &len);host[len]='\0';
    for (int i=0;i<len;i++) if (!(isalnum((unsigned char)host[i])||host[i]=='-'||host[i]=='.'||host[i]=='_')) host[i]='_';
    int *send=malloc((size_t)count*sizeof(int)), *recv=malloc((size_t)count*sizeof(int));
    if (!send || !recv) { MPI_Abort(MPI_COMM_WORLD,22);return 22; }
    value=rank+1;MPI_Allreduce(&value,&sum,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
    if (sum!=3) errors++;
    for (int t=0;t<rounds;t++) {
        for (int i=0;i<count;i++) send[i]=(i+17*rank+t)%251;
        MPI_Sendrecv(send,count,MPI_INT,1-rank,t,recv,count,MPI_INT,1-rank,t,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
        for (int i=0;i<count;i++) if (recv[i]!=(i+17*(1-rank)+t)%251) errors++;
    }
    MPI_Allreduce(&errors,&total_errors,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
    printf("{\"kind\":\"mpi_collective\",\"rank\":%d,\"size\":%d,\"hostname\":\"%s\",\"sum\":%d,\"rounds\":%d,\"elements_per_round\":%d,\"integer_bytes\":%zu,\"errors\":%d,\"total_errors\":%d}\n",rank,size,host,sum,rounds,count,sizeof(int),errors,total_errors);
    fflush(stdout);free(send);free(recv);MPI_Finalize();return total_errors?23:0;
}

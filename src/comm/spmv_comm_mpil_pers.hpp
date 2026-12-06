#ifndef SPMV_COMM_MPIL_PERS_HPP
#define SPMV_COMM_MPIL_PERS_HPP

#include "spmv_comm.hpp"
#include "mpil_compat.hpp"

#include <vector>

class SpMVCommMPILPers : public SpMVComm
{
    public:
        // How init() calls MPI Advance. EXT: init_ext_topo with global column ids, so the
        // locality path can drop a column sent twice into one region. TOPO: init_topo, which
        // numbers every entry uniquely, so nothing is dropped (Cabana's call). TOPO_BYTE:
        // TOPO with MPI_BYTE and counts in bytes, exactly as Cabana's LocalityAware plan
        // passes them. Used to split the Cabana-vs-ABCG LOCALITY gap into its causes.
        enum Call { EXT, TOPO, TOPO_BYTE };

        SpMVCommMPILPers(Call c = EXT) : SpMVComm()
        {
            spmv_req = NULL;
            call = c;
        }

        ~SpMVCommMPILPers()
        {
            MPIL_Request_free(&spmv_req);
        }

        void init(ParMat& A_in, double* sbuf, double* rbuf)
        {
            A = &A_in;
            sendbuf = sbuf;
            recvbuf = rbuf;
            n = A->recv_comm.n_msgs + A->send_comm.n_msgs;

            MPIL_Info* mpil_info;
            MPIL_Info_init(&mpil_info);
            MPIL_Topo* mpil_topo;

            MPIL_Topo_init(A->recv_comm.n_msgs,
                               A->recv_comm.procs.data(),
                               MPI_UNWEIGHTED,
                               A->send_comm.n_msgs,
                               A->send_comm.procs.data(),
                               MPI_UNWEIGHTED,
                               mpil_info,
                               &mpil_topo);
            if (call != EXT)
            {
                init_topo(mpil_topo, mpil_info);
                MPIL_Info_free(&mpil_info);
                MPIL_Topo_free(&mpil_topo);
                return;
            }
            std::vector<long> global_send_idx(A->send_comm.size_msgs);
            for (int i = 0; i < A->send_comm.size_msgs; i++)
            {
                global_send_idx[i] = A->send_comm.idx[i] + A->first_row;
            }
            MPIL_Neighbor_alltoallv_init_ext_topo(sendbuf,
                                                  A->send_comm.counts.data(),
                                                  A->send_comm.ptr.data(),
                                                  global_send_idx.data(),
                                                  MPI_DOUBLE,
                                                  recvbuf,
                                                  A->recv_comm.counts.data(),
                                                  A->recv_comm.ptr.data(),
                                                  A->off_proc_columns.data(),
                                                  MPI_DOUBLE,
                                                  mpil_topo,
                                                  mpil_world(),
                                                  mpil_info,
                                                  &spmv_req);

            MPIL_Info_free(&mpil_info);
            MPIL_Topo_free(&mpil_topo);   
        }

        void start()
        {
            MPIL_Start(spmv_req);
        }

        void wait()
        {
            MPIL_Wait(spmv_req, MPI_STATUS_IGNORE);
        }

    private:
        void init_topo(MPIL_Topo* mpil_topo, MPIL_Info* mpil_info)
        {
            int scale = call == TOPO_BYTE ? (int)sizeof(double) : 1;
            MPI_Datatype type = call == TOPO_BYTE ? MPI_BYTE : MPI_DOUBLE;
            // Kept as members: the counts and displacements outlive init() for the request.
            send_counts.resize(A->send_comm.n_msgs);
            send_displs.resize(A->send_comm.n_msgs);
            recv_counts.resize(A->recv_comm.n_msgs);
            recv_displs.resize(A->recv_comm.n_msgs);
            for (int i = 0; i < A->send_comm.n_msgs; i++)
            {
                send_counts[i] = A->send_comm.counts[i] * scale;
                send_displs[i] = A->send_comm.ptr[i] * scale;
            }
            for (int i = 0; i < A->recv_comm.n_msgs; i++)
            {
                recv_counts[i] = A->recv_comm.counts[i] * scale;
                recv_displs[i] = A->recv_comm.ptr[i] * scale;
            }
            MPIL_Neighbor_alltoallv_init_topo(sendbuf, send_counts.data(), send_displs.data(), type,
                                              recvbuf, recv_counts.data(), recv_displs.data(), type,
                                              mpil_topo, mpil_world(), mpil_info, &spmv_req);
        }

        MPIL_Request* spmv_req;
        Call call;
        std::vector<int> send_counts, send_displs, recv_counts, recv_displs;

};

#endif

// Include inside struct vf::Twin. This file introduces no external allocation
// or queue activity unless VF_SPLIT_QSA is built and VF_SPLIT is enabled.
#ifdef VF_SPLIT_QSA
    int split_mask=0;
    unsigned* split_mail[2]{};
    void init_split() {
        const int requested=option("VF_SPLIT",0);
        require(requested>=0 && requested<=7,"VF_SPLIT expects bits 1, 2, 4");
        if(!requested || qsa_heads!=1 || C<2052 || slots<2 || static_qsa)return;
        require(!split_mail[0] && !split_mail[1],"duplicate split initialization");
        // A row needs 512 chronological IDs. Each rank owns half the rows.
        // Keep the mailbox separate from aux, which mat() can immediately reuse.
        const size_t words=size_t(limit)*256;
        for(int j=0;j<2;j++) {
            auto& e=*dev[j];
            if(e.rank!=j || e.limit!=limit || e.slots!=slots || e.C!=C ||
               e.fixed_tile!=fixed_tile || e.static_qsa || e.trace)return;
        }
        // Twin::init has already enabled both peer directions. Allocate before
        // any graph capture and commit the setting only when both sides fit.
        unsigned* pending_mail[2]{};
        for(int j=0;j<2;j++) {
            auto& e=*dev[j];e.select();
            auto status=cudaMalloc(reinterpret_cast<void**>(&pending_mail[j]),words*sizeof(unsigned));
            if(status==cudaErrorMemoryAllocation) {
                cudaGetLastError();
                if(j) {select();check(cudaFree(pending_mail[0]),"release unused QSA mailbox");}
                select();
                std::fprintf(stderr,"VF_SPLIT disabled, insufficient space for paired QSA mailboxes\n");
                return;
            }
            check(status,"allocate QSA mailbox");
        }
        for(int j=0;j<2;j++) {
            split_mail[j]=pending_mail[j];
            dev[j]->mem.alloc.push_back(split_mail[j]);
            dev[j]->mem.used+=words*sizeof(unsigned);
        }
        select();
        split_mask=requested;
        std::fprintf(stderr,"VF_SPLIT=%d mailbox_bytes_per_rank=%zu\n",split_mask,words*sizeof(unsigned));
    }
    // Called instead of the ordinary target attention stage only when true.
    // All unsupported or unselected cases return before queue submission.
    bool maybe_split(int i,int B,int T,int slot) {
        if(!split_mask || i<0 || i>=40 || (i&3)!=3 || layer[i].linear ||
           B<2 || (B&1) || slot<0 || slot>slots-B || T<1 || T>limit/B)return false;
        const bool verify_width=T<=max_width;
        const int tile_width=verify_width ? fixed_tile : 0;
        if(verify_width && (!tile_width || !(split_mask&1)))return false;
        const bool grid=!verify_width && (split_mask&4) && T==64 && C>=32768;
        if(!verify_width && !(split_mask&2) && !grid)return false;
        if(!vfdualqsa::eligible(B,T,C,tile_width))return false;
        const auto cfg=vflayer::select(vflayer::settings(),i);
        const auto z=tile_width ? vffused::layout(cfg,B,T,C,1,slot,slots,tile_width)
                                : vflayer::layout(cfg,B,T,C,1,slot,slots);
        if(!z.p.cache || z.p.scratch>aux_bytes || z.p.scratch>partner->aux_bytes)return false;
        // Keep the same projection batch and reduction order on both ranks.
        // Only the learned index selection is partitioned. Local K/V, history,
        // head arithmetic and the ordinary post-projection join stay local.
        const int N=B*T;
        vfdualqsa::paired_stage(*this,N,i,[&](Engine& e,bool consume) {
            VF_SCOPE(consume?"attention_split_consume":"attention_split_produce",i,e.rank);
            auto& l=e.layer[i];
            float* k=e.p+N*8192;
            float* v=k+N*512;
            float* iq=v+N*512;
            float* ik=iq+N*512;
            if(!consume) {
                e.share(i,N,true);
                e.mat(e.queue,N,e.mixed,*l.q,e.p);
                e.mat(e.queue,N,e.mixed,*l.k,k);
                e.mat(e.queue,N,e.mixed,*l.v,v);
                e.mat(e.queue,N,e.mixed,*l.iq,iq);
                e.mat(e.queue,N,e.mixed,*l.ik,ik);
            }
            check(vfdualpad::launch_config(cfg,{e.p,k,v,iq,ik,e.rope_delta,nullptr},l.ns,e.y,e.pos,l.cache,e.aux,
                     B,T,C,e.queue,slot,slots,tile_width,e.rank,
                     split_mail[e.rank],split_mail[1-e.rank],consume,nullptr,grid ? 204 : 884),
                  consume ? "consume shared QSA" : "produce shared QSA");
            if(consume)e.mat(e.queue,N,e.y,*l.out,e.block);
        });
        return true;
    }
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

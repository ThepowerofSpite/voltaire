#pragma once
// Included from tp.cuh in namespace vfexpert. These temporary device
// tags never leave the active model. All counts are for one TP2 rank.
inline size_t tp_prepack_bytes(int type) {
    switch(type) {
        case 21:return size_t(detail::tp_blocks)*(128+sizeof(detail::Aux));
#ifdef VFEXPERT_DIRECT3
        case 18:return size_t(detail::tp_blocks)*(128+sizeof(detail::Aux));
#endif
#ifdef VFEXPERT_DIRECT2
        case 16:case 17:case 22:return size_t(detail::tp_blocks)*(96+sizeof(detail::IQ2Aux));
#endif
        default:return 0;
    }
}
inline int tp_prepack_part(cudaStream_t s,const void * raw,int t,void * dest,int first,int count) {
    if(!raw || !dest || raw==dest || (uintptr_t(dest)&15u) || first<0 || count<=0 ||
       first>detail::tp_blocks-count || count%32) detail::invalid("TP2 prepack part");
    const int grid=count/32;
    auto * base=static_cast<uint8_t *>(dest);
    if(t==21 || t==18) {
        auto * q=reinterpret_cast<detail::Nibbles *>(base)+8*first;
        auto * a=reinterpret_cast<detail::Aux *>(base+detail::aux_offset/2)+first;
        if(t==21) {
            detail::pack<<<grid,256,0,s>>>(static_cast<const detail::block_iq3_s *>(raw),q,a);
            return direct_iq3_s;
        }
#ifdef VFEXPERT_DIRECT3
        detail::pack3<<<grid,256,0,s>>>(static_cast<const detail::block_iq3_xxs *>(raw),q,a);
        return direct_iq3_xxs;
#endif
    }
#ifdef VFEXPERT_DIRECT2
    if(t==16 || t==17 || t==22) {
        auto * q=reinterpret_cast<detail::IQ2N *>(base)+8*first;
        auto * a=reinterpret_cast<detail::IQ2Aux *>(base+detail::aux2_offset/2)+first;
        switch(t) {
            case 16:detail::pack2<<<grid,256,0,s>>>(static_cast<const detail::block_iq2_xxs *>(raw),q,a);break;
            case 17:detail::pack2<<<grid,256,0,s>>>(static_cast<const detail::block_iq2_xs *>(raw),q,a);break;
            case 22:detail::pack2<<<grid,256,0,s>>>(static_cast<const detail::block_iq2_s *>(raw),q,a);break;
        }
        return direct_iq2;
    }
#endif
    detail::invalid("TP2 prepack type");return -1;
}
inline int tp_prepack(cudaStream_t s,const void * raw,int t,void * dest) {
    return tp_prepack_part(s,raw,t,dest,0,detail::tp_blocks);
}
// Optional host upload. The caller's staging buffer is reused in order on s.
// Keep the host TP slice and scratch alive until copy completion.
inline int tp_stage(cudaStream_t s,const void * host,int t,void * dest,void * staging,size_t capacity) {
    if(!host || !staging || dest==staging || !tp_prepack_bytes(t))
        detail::invalid("TP2 staging");
    const int stride=t==21 ? 110 : t==18 ? 98 : t==22 ? 82 : t==17 ? 74 : 66;
    const int per=capacity/stride>=size_t(detail::tp_blocks) ? detail::tp_blocks :
                  int(capacity/stride/32)*32;
    if(!per)detail::invalid("TP2 staging size");
    int result=0;
    for(int i=0;i<detail::tp_blocks;i+=per) {
        const int count=detail::tp_blocks-i<per ? detail::tp_blocks-i : per;
        const auto * p=static_cast<const uint8_t *>(host)+size_t(i)*stride;
        if(cudaMemcpyAsync(staging,p,size_t(count)*stride,cudaMemcpyHostToDevice,s)!=cudaSuccess)
            detail::invalid("TP2 stage copy");
        result=tp_prepack_part(s,staging,t,dest,i,count);
    }
    return result;
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

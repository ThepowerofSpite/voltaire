#pragma once
// Host-only guard. No kernel, workspace, allocation or graph node is added.
namespace vfexpert { namespace tail {
constexpr int selected(int n) {
    switch(n){
        case 7: case 14: case 21: case 28: return 2; // P4, y = 2N
        case 35: case 42: case 49:       return 1; // P6, y = N
        default:                         return 0;
    }
}
constexpr bool eligible(int active,int width,int n) {
    return width==7&&active>=1&&active<8&&n==7*active&&selected(n)!=0;
}
constexpr bool mask3_type(int t){
    return t==2016||t==2017||t==2022||t==1021||t==1018;
}
constexpr int action(int n,int tg,int tu,int td) {
    if(!selected(n)||tg!=tu)return 0;
    if(tg==29)return n>16&&td==2016?1:0;
    return mask3_type(tg)&&mask3_type(td)?selected(n):0;
}
} } // namespace vfexpert::tail
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

#pragma once
// How many drafts a conversation may ask for: a wider pass is allowed only while passes of that width give more tokens than they cost (ruling of t21, 2026-12-18).
// price: tokens a pass of this width must give to beat one token at a time, measured as ms per pass / ms per single token (one conversation, 8k).
namespace vf {
class DraftWidth {
    static constexpr int CLASSES=5,RETRY=16;                               // a width that did not earn its price is tried again after so many passes
    static constexpr int width[CLASSES]={4,8,16,32,64};
    static constexpr double price[CLASSES]={1.5,2.2,3.3,3.8,4.5};
    double mean[CLASSES]; int blocked[CLASSES]={},pass=0;
    static int of(int rows) { int c=0; while(c<CLASSES-1&&width[c]<rows) ++c; return c; }
public:
    DraftWidth() { for(int c=0;c<CLASSES;++c) mean[c]=2*price[c]; }
    int drafts(int most) const {                                           // at most this many now; 0: one token at a time
        int n=pass>=blocked[0] ? width[0]-1 : 0;                           // a width needs all widths from 8 up to it to be worth their price; 4 is what is left when 8 is not
        for(int c=1;c<CLASSES&&pass>=blocked[c];++c) n=width[c]-1;
        return n<most ? n : most; }
    void gave(int rows,int tokens) {                                       // a pass of so many rows for this conversation gave so many tokens
        ++pass; if(rows<2) return;
        const int c=of(rows); mean[c]+=0.25*(tokens-mean[c]);
        if(mean[c]<price[c]) { blocked[c]=pass+RETRY; mean[c]=1.25*price[c]; } }
};
constexpr int DraftWidth::width[]; constexpr double DraftWidth::price[];
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

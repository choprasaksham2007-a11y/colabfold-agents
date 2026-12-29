"""Independent inverse map and raw half checks for PR 1113. No GPU, model or data."""
from collections import Counter
from pathlib import Path
import argparse, hashlib, struct, math, subprocess

REV='1695261df7447c6fac32576ff23b9afa80e33dc0'
FILES={'denoisegemm90':'17cc0fc2adc436031f4e965c23a95d784b620c4494c35eaab3259b4d499f15e6',
       'diffusion':'a2bb3a045f36ac2ef09bbee8d182cc0c74ba2e727b1a5aeb3408a3534c0004df'}

def pin(repo):
    for name,sha in FILES.items():
        src=subprocess.check_output(['git','-C',str(repo),'show',REV+':af3/src/'+name+'.cuh'])
        assert hashlib.sha256(src).hexdigest()==sha
        if name=='denoisegemm90':
            lines=src.decode().splitlines()
            for n,text in {262:'(h2 & 0x7c007c00u) + 0x04000400u',7653:'nQG = 12 * p.per',
                           7793:'accH[0] = 0x7c000000u',7804:'0x3715u : 0x6240u',
                           7810:'tg + g < p.ntok',7814:'tg + g + 8 < p.ntok',
                           7852:'r0 < p.liveM',7856:'r1 < p.liveM',
                           7951:'r0 < p.liveM',7955:'r1 < p.liveM',
                           8018:'0x80008000u',8019:'atomicOr(p.pvOvf, 1u)',8020:'atomicOr(p.pvDiag, 0x20u)',
                           8053:'std::min(xRows, M)',8069:'pw.liveM = lm'}.items():
                assert text in lines[n-1],(n,text)
    print('Pinned',REV,'verified caller and kernel file hashes')

def raw_bits():
    # Compare every half, including signed infinities and all NaNs, against
    # the language runtime's binary16 decoder, both alone and paired.
    masks=(0x0000,0x7bff,0xfc00,0x7e01)
    count=0
    for h in range(65536):
        for mate in masks:
            for a,b in ((h,mate),(mate,h)):
                val=(b<<16)|a
                x,y=struct.unpack('<ee',val.to_bytes(4,'little'))
                expected=(0 if math.isfinite(x) else 0x8000) | (0 if math.isfinite(y) else 0x80000000)
                bits=((val&0x7c007c00)+0x04000400)&0x80008000
                assert expected==bits
                count+=1
    assert ((0x7c000000&0x7c007c00)+0x04000400)&0x80008000==0x80000000
    print('binary16 packed comparisons',count)

def qkg():
    # Invert from a desired channel via the symmetric 32-row weight permutation.
    # The 4 groups of 192 columns start on head and 32-channel boundaries.
    for strip in range(4):
        visited=set()
        for c in range(192*strip,192*strip+192):
            phys=(c & ~31) | ((c & 6)<<2) | ((c>>3 & 3)<<1) | (c&1)
            col=phys-192*strip
            j,t=divmod(col,8)
            tig,b=divmod(t,2)
            gg,j4=divmod(j,4)
            cc=192*strip+32*gg+8*tig
            assert cc+2*j4+b==c
            # Q-only bias base in packed 32-bit words; each load spans four pairs.
            bias=(cc-192*strip)//2
            assert bias%4==0 and bias+3<96
            head,d=divmod(c,48)
            ofs=(cc//48)*64+cc%48
            assert ofs+2*j4+b==head*64+d
            for side in (0,1):
                idx=8*gg+side+2*j4
                assert (idx,b,tig) not in visited and idx==2*j+side
                visited.add((idx,b,tig))
        assert len(visited)==384
        # Independently recover the locations of all eight-byte padding stores.
        for pair in range(2):
            for lane in range(4):
                h=strip*4+2*pair+int(lane<2)
                gg=3*pair
                first=192*strip+gg*32+lane*8
                last=first+64
                offset=lambda c: c//48*64+c%48
                dest=(offset(first)-lane*8+48+(lane-2)*8 if lane>=2
                      else offset(last)-16-lane*8+48+lane*8)
                assert dest==h*64+48+(lane%2)*8
    print('Q/K and gate inverse channel, bias, register and padding checks passed')

def vmap(fault=False):
    # Start at vtExpandK's consumer position; invert it to obtain writer warp and byte.
    for tok in range(64):
        for c in range(768):
            h,d=divmod(c,48)
            pos=(tok>>4)*128 + ((tok&6)<<1) + ((tok&8)>>2) + (tok&1)
            read=(d>>3)*512+(d&7)*16+pos
            d8,within=divmod(read,512)
            warp,sub=divmod(within,128)
            lane,byte=divmod(sub,4)
            g,tig=(lane//4%2)+2*(lane%4),lane//8
            # Writer lane is (g,tig), and receives the other g parity by xor 4.
            src=((0x3715 if g&1 else 0x6240)>>(4*byte))&7
            orig_g=g^int(src>=4)
            if fault:orig_g=g
            j=(h%4)*6+d8
            actual_t=16*warp+orig_g+8*((src>>1)&1)
            actual_c=(h//4)*192+8*j+2*tig+(src&1)
            assert (tok,c)==(actual_t,actual_c),(tok,c,actual_t,actual_c)
    print('V consumer inverse checks',64*768)

def schedule(n,samples,sms):
    rows=n*samples
    M=((rows+15)//16)*16
    nt=(n+63)//64
    U=(M+63)//64
    cont=n%16==0
    UV=(rows+63)//64 if cont else samples*nt
    p=min(sms//16,(U+2)//3)
    pv=min((sms-12*p)//4,(UV+2)//3)
    assert p>=1 and pv>=1 and 12*p+4*pv<=sms
    for limit,width in ((U,p),(UV,pv)):
        for u in range(limit):
            q,sj=divmod(u,width)
            turn,w=divmod(q,3)
            ub=sj+turn*3*width
            assert ub+w*width==u and sj+w*width+turn*3*width==u
            assert (ub+w*width+3*width<limit)==(u+3*width<limit)
            assert w < sum(ub+j*width<limit for j in range(3))
    # Inverse V for all full/tail groups of each sample, independent of strip.
    count=0
    for s in range(samples):
        for t in range(0,n,16):
            if cont:
                u,within=divmod(s*n+t,64)
                issue=64*u
                assert divmod(issue+within,n)==(s,t)
            else:
                u=s*nt+t//64
                within=t%64
                issue=(u//nt)*n+(u%nt)*64
            assert issue+within==s*n+t and u<UV and within%16==0
            count+=min(n-t,16)
    assert count==rows and (U-1)*64<rows<=M<=U*64
    # Every row of the last Q/K/gate tile is separately checked, even when
    # a physical output row exists in the allocated but padded range.
    origin=(U-1)*64
    for w in range(4):
        for g in range(8):
            for side in (0,1):
                r=origin+16*w+g+8*side
                assert (r<min(rows,M))==(r<rows)
                assert not (r<rows and r>=M)
    return (int(cont),int(rows!=M),int(M%64!=0))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('repo',type=Path)
    cli.add_argument('--break-shuffle',action='store_true')
    a=cli.parse_args()
    assert __debug__
    pin(a.repo)
    vmap(a.break_shuffle)
    qkg()
    raw_bits()
    result=Counter(schedule(n,5,s) for s in (114,132) for n in range(577,2049))
    result.update(schedule(n,1,s) for s in (114,132) for n in (3071,3072,3073))
    print('Inverse launch checks',sum(result.values()),sorted(result.items()))
if __name__=='__main__':main()

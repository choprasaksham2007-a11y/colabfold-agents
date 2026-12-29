"""Check clean application in all six orders and isolated builds in combination."""
from pathlib import Path
import argparse
import hashlib
from join_sources import combine
from p8t_build import inputs, bc, TARGETS

COMBINED="6bb809cf27be62584f5162678eee87e683f3ed771c5a86028181a7788bbae2d7"


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repo', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('first', type=Path)
    cli.add_argument('second', type=Path)
    cli.add_argument('last', type=Path)
    cli.add_argument('--history',type=Path)
    cli.add_argument('--read-only',action='store_true')
    opts=cli.parse_args()
    if not __debug__:
        cli.error('Enable assertions')
    _,_,dep=inputs(opts.repo,opts.history)
    combined=combine(opts.repo,opts.history)
    if hashlib.sha256(combined.encode()).hexdigest()!=COMBINED:
        raise ValueError('Unexpected source after combining switches')
    opts.out.mkdir(exist_ok=True,parents=True)
    for family in ['primary','neighbors']:
        code=bc.isolated(combined,dep,family)
        code=("#define AF3_FL8_BIAS_XOR 1\n#define AF3_FL8_SPLIT_MASK_OFFSET 1\n"
              "#define AF3_FL8_P8T_MASK 1\n")+code
        stem=opts.out/(family+"-all")
        if not opts.read_only:
            print("Compiling",stem.name,flush=True)
            bc.compile_source(code,stem,'base','normal')
        if stem.with_suffix('.cu').read_text()!=code:
            raise ValueError("Source mismatch")
        merged=bc.parse(stem)
        if family=='primary':
            expect=bc.parse(opts.first/'351-primary-normal-on')
            assert len(expect)==16
        else:
            expect=bc.parse(opts.second/'neighbors-normal-on')
            assert len(expect)==42
            p8t=bc.parse(opts.last/'target-normal-on')
            assert p8t.keys()==TARGETS
            expect.update(p8t)
        base=bc.parse(opts.second/(family+"-normal-base"))
        assert merged==expect and base.keys()==merged.keys()
        changes=[k for k in merged if merged[k]!=base[k]]
        print(f"PASS {family} {len(merged)} match standalone, {len(changes)} changed",flush=True)
        assert len(changes)==4


if __name__=='__main__':
    main()

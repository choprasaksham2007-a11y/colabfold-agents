"""Independent backward walk from each zero-based exclusive stop, with coverage checks."""
import csv
import hashlib
import itertools
import sys
from pathlib import Path

HEADER = 'a,b,rows,late,trim,skip,partial,fault,rep,s,head,stop,width,slot,tag,noise,projection'
FOCUS = (160, 161)
EXTRA = ((201, 201), (158, 201), (201, 119))


def scenarios():
    for b, rows in itertools.product(range(97, 198), (1500, 1505)):
        cuts = EXTRA if b in FOCUS else EXTRA[:1]
        ptrs = list(itertools.product((0, 1), repeat=2)) if b in FOCUS else [(1, 1)]
        for (late, trim), (skip, partial), fault, rep in itertools.product(cuts, ptrs, (0, 1), (0, 1)):
            yield (93, b, rows, late, trim, skip, partial, fault, rep)


def backward(spec):
    a, b, rows, late, trim, _, _, fault, _ = spec
    # All tested first spans contain 91 steps. The shorter head leaves 20 complete groups.
    head = {1500: 91, 1505: 11}[rows]
    ends = {a-1, b-1, late-1, 200}
    if trim < late:
        ends.add(next(z for z in range(trim-1, late) if (late-1-z) % 4 == 0))
    table = {s: (head, head+1, 1, 0, s, s, s) for s in range(1, head+1)}
    start = head+1
    for end in sorted(ends):
        assert end >= start
        cursor = end
        while cursor-4 >= start:
            cursor -= 4
            for s in range(cursor, cursor+4):
                slot = s % 4 if fault else s-cursor
                table[s] = (head, end, 4, slot, cursor+slot, s, s)
        for s in range(start, cursor):
            table[s] = (head, cursor, 1, 0, s, s, s)
        start = end
    assert sorted(table) == list(range(1, 200))
    return table


def verify(path):
    assert __debug__
    seen = set()
    remaining = set(scenarios())
    bad = {}
    mismatch = {0: 0, 1: 0}
    with path.open(newline='') as f:
        data = csv.reader(f)
        assert next(data) == HEADER.split(',')
        for spec, records in itertools.groupby(data, key=lambda fields: tuple(map(int, fields[:9]))):
            assert spec in remaining, spec
            remaining.remove(spec)
            table = backward(spec)
            a, b, rows, late, trim, skip, partial, fault, rep = spec
            errors = []
            for fields in records:
                s, *tail = map(int, fields[9:])
                assert tuple(tail) == table.pop(s), fields
                if tail[4] != s:
                    assert fault and a-1 <= s < b-1 and tail[2] == 4
                    errors.append(s)
            assert not table
            mismatch[fault] += len(errors)
            if fault:
                key = b, late, trim
                assert bad.setdefault(key, sorted(errors)) == sorted(errors)
            assert spec not in seen
            seen.add(spec)
    assert not remaining and len(seen) == 984
    assert mismatch[0] == 0 and mismatch[1] > 0
    assert len(bad) == 105
    print('CSV SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    print('Series', len(seen), 'rows', len(seen)*199, 'per arm', len(seen)*199//2)
    print('Wrong tags: correct', mismatch[0], 'fault', mismatch[1])
    blind = [b for b in range(97, 198) if not bad[b, 201, 201]]
    assert blind == list(range(97, 198, 4))
    print('Window only: fault visible', 101-len(blind), 'of 101 cutoffs')
    for late, trim in EXTRA:
        for b in FOCUS:
            errors = bad[b, late, trim]
            if errors:
                assert errors == list(range(min(errors), max(errors)+1))
            print('b', b, 'late', late, 'trim', trim, 'wrong', len(errors),
                  's', f'{min(errors)}..{max(errors)}' if errors else '-')


if __name__ == '__main__':
    verify(Path(sys.argv[1]))

"""Streaming replay: induction over live components proves every root's closure."""
import hashlib
import json
import sqlite3
import re
from collections import Counter
from pathlib import Path
from contextlib import contextmanager
from functools import lru_cache

TARGETS = ('H2O', 'CO2', 'N2', 'HCl')
_UNSPECIFIED = object()


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def read_db(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    try:
        yield db
    finally:
        db.close()


def immutable_hash(path):
    wal = Path(str(Path(path).resolve()) + '-wal')
    require(not wal.exists() or wal.stat().st_size == 0, f'nonempty source WAL: {wal}')
    return digest(path)


def table_hash(db):
    h = hashlib.sha256()
    for table, key in (('metadata','key'), ('components','id'), ('events','id'), ('sources','atom')):
        h.update(table.encode())
        for row in db.execute(f'select * from {table} order by {key}'):
            h.update((json.dumps(row, ensure_ascii=True, separators=(',', ':'))+'\n').encode())
    return h.hexdigest()


def derived_hash(db):
    """Seal derived rows separately from the unchanged four-table input hash."""
    h = hashlib.sha256()
    for table in ('targets', 'hydrogen'):
        h.update(table.encode())
        for row in db.execute(f'select * from {table} order by component'):
            h.update((json.dumps(row, ensure_ascii=True, separators=(',', ':'))+'\n').encode())
    return h.hexdigest()


def formula_inventory(text):
    tokens = re.findall(r'([A-Z][a-z]*)(\d*)', text)
    require(tokens and ''.join(e+n for e,n in tokens) == text, f'invalid formula {text}')
    result = Counter()
    for e, n in tokens:
        require(not n or int(n) > 0, 'invalid formula count')
        result[e] += int(n or 1)
    return result


def equation(before, after, raw=_UNSPECIFIED):
    sides = [Counter(c['formula'] for c in side) for side in (before, after)]
    common = sides[0] & sides[1]
    expected_net = [side - common for side in sides]
    if raw is None:
        require(not any(expected_net), 'missing nonzero event equation')
    elif raw is not _UNSPECIFIED:
        parts = raw.split('->')
        require(len(parts) == 2, f'invalid equation {raw}')
        parsed = []
        for part in parts:
            counts = Counter()
            for term in part.split('+'):
                match = re.fullmatch(r'\s*(?:(\d+)\s*\*?\s*)?([A-Z][A-Za-z0-9]*)\s*', term)
                require(match is not None, f'invalid equation term {term}')
                n, formula = match.groups()
                require(n is None or int(n) > 0, 'invalid equation coefficient')
                formula_inventory(formula)
                counts[formula] += int(n or 1)
            parsed.append(counts)
        canceled = parsed[0] & parsed[1]
        require([side - canceled for side in parsed] == expected_net,
                f'equation stoichiometry mismatch: {raw}')
    return ' -> '.join(' + '.join((f'{n} ' if n > 1 else '')+f for f,n in sorted(s.items())) for s in sides)


@lru_cache(maxsize=100000)
def typed_signature(symbols, bonds):
    from rdkit import Chem
    mol = Chem.RWMol()
    for symbol in symbols:
        a = Chem.Atom(symbol)
        a.SetNoImplicit(True)
        mol.AddAtom(a)
    orders = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for a,b,o in bonds:
        require(a != b and o in orders, 'invalid bond order/endpoints')
        require(mol.GetBondBetweenAtoms(a,b) is None, 'duplicate bond')
        mol.AddBond(a,b,orders[o])
    require(len(Chem.GetMolFrags(mol)) == 1, 'disconnected component topology')
    return Chem.MolToSmiles(mol, canonical=True)


@lru_cache(maxsize=100000)
def graph_signature(graph):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(graph, sanitize=False)
    require(mol is not None, f'invalid component SMILES: {graph}')
    require(all(a.GetNumExplicitHs() == 0 for a in mol.GetAtoms()), 'graph must contain explicit H atoms')
    symbols = tuple(a.GetSymbol() for a in mol.GetAtoms())
    bonds = []
    for b in mol.GetBonds():
        order = b.GetBondTypeAsDouble()
        require(order in (1,2,3), 'unsupported graph bond order')
        bonds.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(order)))
    return Counter(symbols), typed_signature(symbols, tuple(bonds))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def component(row):
    cid, graph, atoms, bonds, formula, producer, frame = row
    atoms = tuple(json.loads(atoms))
    bonds = tuple(tuple(map(int, b.split('-'))) for b in json.loads(bonds))
    require(len(set(atoms)) == len(atoms), f'duplicate atoms {cid}')
    require(all(a in atoms and b in atoms for a, b, _ in bonds), f'bond outside {cid}')
    return dict(id=cid, graph=graph, atoms=atoms, bonds=bonds, formula=formula,
                producer=producer, frame=frame)


def without_h(c, h):
    return (frozenset(a for a in c['atoms'] if a != h),
            frozenset((min(a, b), max(a, b), o) for a, b, o in c['bonds'] if h not in (a, b)))


def counterpart(c, h, candidates):
    return [x['id'] for x in candidates if without_h(c, h) == without_h(x, -1)]


def neighbors(c, h):
    return [b if a == h else a for a, b, _ in c['bonds'] if h in (a, b)]


def replay(db, frames, step_fs, sink=None, atom_types=None):
    """One pass, no target ancestor recursion; checks every component and event."""
    metadata = dict(db.execute('select key,value from metadata'))
    require(int(metadata['frames']) == frames and int(metadata['last_traced_frame']) == frames - 1,
            'incomplete input time coverage')
    sources = {r[0]: r[1:] for r in db.execute('select atom,initial_component,source,source_unit from sources')}
    require(atom_types is not None and set(atom_types) == set(sources), 'raw atom set differs from sources')
    units = {}
    for root, role, unit in sources.values():
        if role == 'unmapped_K' and unit is None:
            continue
        require(unit and units.setdefault(unit, (root, role)) == (root, role), 'source_unit reused across roots')
    rows = iter(db.execute('select id,graph,atoms,bonds,formula,producer,born_frame from components order by id'))
    live, pending, elements = {}, {}, {}
    counts, initial, roles = Counter(), Counter(), Counter()
    from rdkit import Chem
    def take(row):
        c = component(row)
        require(c['id'] not in live, 'duplicate live component')
        if atom_types is not None:
            require(all(a in atom_types for a in c['atoms']), 'unknown atom identity')
            actual = Counter(atom_types[a] for a in c['atoms'])
            declared = formula_inventory(c['formula'])
            require(actual == declared, f'wrong type-map/formula {c["id"]}')
            inventory, signature = graph_signature(c['graph'])
            require(inventory == actual, f'graph atom inventory mismatch {c["id"]}')
            positions = {a:i for i,a in enumerate(c['atoms'])}
            bonds = tuple(sorted((min(positions[a],positions[b]), max(positions[a],positions[b]), o) for a,b,o in c['bonds']))
            require(signature == typed_signature(tuple(atom_types[a] for a in c['atoms']), bonds),
                    f'graph/bond topology mismatch {c["id"]}')
            check_target(c, atom_types)
        return c
    row = next(rows, None)
    while row is not None and row[5] == 0:
        c = take(row)
        require(c['frame'] == 0, 'source born after zero')
        mol = Chem.MolFromSmiles(c['graph'], sanitize=False)
        require(mol is not None, 'invalid initial graph')
        inventory = Counter(a.GetSymbol() for a in mol.GetAtoms())
        # Graph SMILES has implicit H; formula is checked against atom-type inventory below.
        role = ('initial_stock' if c['formula'] in TARGETS else
            'X' if c['formula'] == 'ClO4' else ('unmapped_K' if c['formula'] == 'K' else 'A'))
        require((role != 'A' or ('C' in inventory and 'N' in inventory)) and c['formula'] != 'H',
                'invalid A or free-H initial root')
        require(all(a in sources and sources[a][0] == c['id'] and sources[a][1] == role
                    for a in c['atoms']), 'initial source role mismatch')
        require(len({sources[a][2] for a in c['atoms']}) == 1, 'inconsistent source_unit within root')
        require(not set(c['atoms']) & elements.keys(), 'overlapping initial atoms')
        for a in c['atoms']:
            elements[a] = role
        roles[role] += 1
        live[c['id']] = c
        if c['formula'] in TARGETS:
            initial[c['formula']] += 1
            if sink: sink.execute('insert into targets values(?,?,?,?)', (c['id'], c['formula'], 0, 'initial'))
        row = next(rows, None)
    require(set(elements) == set(sources), 'orphan source atoms')
    ncomponents, nevents, last_frame, last_id = len(live), 0, 0, 0
    hstatus = Counter()
    births = {}
    def save_h(record):
        hstatus[record[-1]] += 1
        if sink: sink.execute('insert into hydrogen values(?,?,?,?,?,?,?,?,?,?,?)', record)
    for eid, frame, before_json, after_json, parents_json, raw_equation in db.execute('select * from events order by id'):
        require(eid > last_id and last_frame <= frame < frames, 'cycle/order/time failure')
        bids, aids, parents = map(json.loads, (before_json, after_json, parents_json))
        require(len(set(bids)) == len(bids) and len(set(aids)) == len(aids), 'duplicate event links')
        require(bids and aids and all(i in live for i in bids), f'missing/consumed precursor event {eid}')
        before = [live[i] for i in bids]
        require(set(parents) == {c['producer'] for c in before if c['producer']}, f'wrong parents {eid}')
        require(all(p < eid for p in parents), 'cycle')
        while row is not None and row[6] <= frame:
            births[row[0]] = take(row)
            row = next(rows, None)
        after = []
        for aid in aids:
            require(aid in births, f'component/birth order {eid}')
            c = births.pop(aid)
            require(c['producer'] == eid and c['frame'] == frame, f'wrong producer {aid}')
            after.append(c)
        ba = [a for c in before for a in c['atoms']]
        aa = [a for c in after for a in c['atoms']]
        require(len(set(aa)) == len(aa) and Counter(ba) == Counter(aa), f'wrong atom counterpart {eid}')
        equation(before, after, raw_equation)
        for c in before:
            if c['id'] in pending:
                h, provider, born, donor, xids, donor_neighbors = pending.pop(c['id'])
                products = [x for x in after if h in x['atoms']]
                product = products[0]
                acceptors = counterpart(product, h, before)
                an = neighbors(product, h)
                ready = len(donor_neighbors) == len(an) == len(xids) == len(acceptors) == 1
                save_h((c['id'], h, provider, eid, (frame-born)*step_fs, donor,
                        json.dumps(xids), product['id'], json.dumps(acceptors),
                        json.dumps([donor_neighbors, an]), 'READY' if ready else 'NOT_READY_ambiguous_counterpart'))
        for c in after:
            if c['formula'] == 'H':
                require(len(c['atoms']) == 1 and not c['bonds'], 'false isolated H formula')
                h = c['atoms'][0]
                donor = next(x for x in before if h in x['atoms'])
                pending[c['id']] = (h, eid, frame, donor['id'], counterpart(donor, h, after), neighbors(donor, h))
            if c['formula'] in TARGETS:
                counts[c['formula']] += 1
                if sink: sink.execute('insert into targets values(?,?,?,?)', (c['id'], c['formula'], eid, 'entry'))
        for cid in bids:
            del live[cid]
        live.update((c['id'], c) for c in after)
        ncomponents += len(after)
        nevents += 1
        last_frame, last_id = frame, eid
    require(row is None and not births, 'unlinked component')
    require(ncomponents == db.execute('select count(*) from components').fetchone()[0], 'component coverage')
    for cid, (h, provider, born, donor, xids, dn) in pending.items():
        save_h((cid, h, provider, None, (frames-1-born)*step_fs, donor, json.dumps(xids), None,
                '[]', json.dumps([dn, []]), 'NOT_READY_censored'))
    return dict(events=nevents, components=ncomponents, entries={f: counts[f] for f in TARGETS},
                initial_stock={f: initial[f] for f in TARGETS}, initial_roles=dict(roles),
                source_atoms=len(sources), hydrogen=dict(hstatus), frames=frames, step_fs=step_fs,
                proof='All initial roots checked; every live transition atom-balanced; exact producer parents; all components consumed or live; hence every indexed root has complete acyclic prerequisite closure.')


def check_target(c, atom_types):
    patterns = {'H2O': [('H','O'),('H','O')], 'CO2': [('C','O'),('C','O')],
                'N2': [('N','N')], 'HCl': [('Cl','H')]}
    if c['formula'] in patterns:
        actual = sorted(tuple(sorted((atom_types[a], atom_types[b]))) for a,b,_ in c['bonds'])
        require(actual == sorted(patterns[c['formula']]), f'invalid target connectivity {c["id"]}')


def initialize(source, output):
    source_hash = immutable_hash(source)
    out = sqlite3.connect(output, uri=True)
    out.execute('pragma journal_mode=WAL')
    out.execute('attach database ? as source', (Path(source).resolve().as_uri() + '?mode=ro',))
    out.execute('begin')
    for table in ('metadata', 'components', 'events', 'sources'):
        sql = out.execute('select sql from source.sqlite_master where name=?', (table,)).fetchone()[0]
        out.execute(sql)
        out.execute(f'insert into {table} select * from source.{table}')
    out.commit()
    require(immutable_hash(source) == source_hash, 'source changed during snapshot copy')
    out.executescript('''CREATE TABLE targets(component INTEGER PRIMARY KEY, formula TEXT, event INTEGER, kind TEXT);
        CREATE TABLE hydrogen(component INTEGER PRIMARY KEY, atom INTEGER, provider INTEGER, consumer INTEGER,
        lifetime_fs REAL, donor INTEGER, donor_residuals TEXT, product INTEGER, acceptors TEXT, neighbors TEXT, status TEXT);
        CREATE TABLE completion(key TEXT PRIMARY KEY,value TEXT);''')
    out.commit()
    return out
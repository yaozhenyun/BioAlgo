import os
for _env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_env] = '2'

import argparse
import heapq
import itertools
import json
import math
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from scipy.special import logsumexp


ROW = 128
SCAN = 32768
COL = 256
REQUIRED = ('counts','count_mask','starts','ends','gene_ids','gene_to_bin','bin_ids',
            'bin_chromosomes','section_ids','reference_mask','coordinates',
            'image_available','image_mask','image_coordinates','image_rgb')


def blocks(n, size=ROW):
    for i in range(0, n, size):
        yield slice(i, min(n, i+size))


class Buffers:
    def __init__(self, directory, disk, n):
        self.directory = directory
        self.disk = disk
        self.idx = np.int32 if n <= np.iinfo(np.int32).max else np.int64

    def new(self, shape, dtype, value=None):
        if np.isscalar(shape):
            shape = (int(shape),)
        if self.disk and math.prod(shape):
            with tempfile.TemporaryFile(dir=self.directory) as f:
                out = np.memmap(f, mode='w+', dtype=dtype, shape=shape)
        else:
            out = np.empty(shape, dtype=dtype)
        if value is not None:
            if out.ndim == 0:
                out[()] = value
            else:
                width = max(1, math.prod(out.shape[1:])*out.itemsize)
                for sl in blocks(len(out), min(SCAN, max(1, (4 << 20)//width))):
                    out[sl] = value
        return out

    def indices(self, n, predicate=None):
        if predicate is None:
            out = self.new(n, self.idx)
            for sl in blocks(n, SCAN):
                out[sl] = np.arange(sl.start, sl.stop, dtype=self.idx)
            return out
        size = sum(np.count_nonzero(predicate(sl)) for sl in blocks(n, SCAN))
        out = self.new(size, self.idx)
        p = 0
        for sl in blocks(n, SCAN):
            z = np.flatnonzero(predicate(sl)) + sl.start
            out[p:p+len(z)] = z
            p += len(z)
        return out


def header(z, key):
    with z.open(key+'.npy') as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            return np.lib.format.read_array_header_1_0(f)
        if version in ((2, 0), (3, 0)):
            # These formats have the same length framing. The approved plain
            # array dtypes have ASCII descriptors, even in a UTF-8 v3 header.
            # The caller uses only shape; np.load decodes the actual payload.
            return np.lib.format.read_array_header_2_0(f)
        raise ValueError('Unsupported NPY format version: %r' % (version,))


def observe(path, directory):
    with zipfile.ZipFile(path) as z:
        s,g = header(z,'counts')[0]
        b, = header(z,'bin_ids')[0]
        keys = REQUIRED + (('spatial_valid_mask',) if 'spatial_valid_mask.npy' in z.namelist() else ())
        input_bytes = sum(z.getinfo(k+'.npy').file_size for k in keys)
        estimate = input_bytes + 29*s*b + 1152*s + 192*(g+b) + (64 << 20)
        mem = Buffers(directory, estimate > 3*(1 << 30), s)
        if mem.disk:
            data = {}
            for k in keys:
                dst = Path(directory)/(k+'.npy')
                with z.open(k+'.npy') as src, dst.open('wb') as f:
                    shutil.copyfileobj(src,f,1 << 20)
                shape = header(z,k)[0]
                data[k] = np.load(dst, allow_pickle=False, mmap_mode='r' if math.prod(shape) else None)
                dst.unlink()
        else:
            with np.load(path, allow_pickle=False) as f:
                data = {k:f[k] for k in keys}
    return data, mem


def ordered(mem, ids, keys):
    # Lexicographic keys in decreasing priority, spot/index as last key.
    def run(rows):
        return rows[np.lexsort((rows,) + tuple(a[rows] for a in reversed(keys)))]
    if len(ids) <= SCAN or (not mem.disk and len(ids) <= 250000):
        return run(ids)
    runs = mem.new(len(ids), mem.idx)
    spans = list(blocks(len(ids),SCAN))
    for sl in spans:
        runs[sl] = run(ids[sl])
    def stream(sl):
        for i in runs[sl]:
            j = int(i)
            yield tuple(a[j].item() for a in keys) + (j,)
    result = mem.new(len(ids),mem.idx)
    it = heapq.merge(*(stream(sl) for sl in spans))
    for sl in spans:
        result[sl] = np.fromiter((v[-1] for v in itertools.islice(it,sl.stop-sl.start)),dtype=mem.idx)
    return result


def runs_of(order, key):
    if not len(order):
        return
    start = 0
    previous = key[order[0]]
    for sl in blocks(len(order),SCAN):
        vals = key[order[sl]]
        change = np.r_[vals[0] != previous, vals[1:] != vals[:-1]]
        for end in np.flatnonzero(change) + sl.start:
            yield start, int(end)
            start = int(end)
        previous = vals[-1]
    yield start,len(order)


def median_column(mem, ids, axis, center=None):
    if len(ids) <= SCAN:
        x = axis[ids].astype(np.float64)
        return float(np.median(x if center is None else np.abs(x-center)))
    x = mem.new(len(ids),np.float64)
    for sl in blocks(len(ids),SCAN):
        v = axis[ids[sl]].astype(np.float64)
        x[sl] = v if center is None else np.abs(v-center)
    j = ordered(mem,mem.indices(len(x)),(x,))
    return float((x[j[(len(j)-1)//2]]+x[j[len(j)//2]])/2)


def diagnostic(stage, mechanism_id, **kw):
    print('[bioalgo-diagnostic] '+json.dumps(dict(stage=stage,mechanism_id=mechanism_id,**kw),separators=(',',':'),allow_nan=False))


class Genome:
    def __init__(self, obs):
        self.b = len(obs['bin_ids'])
        gtb = obs['gene_to_bin']
        canonical = np.lexsort((obs['gene_ids'],obs['ends'],obs['starts'],gtb))
        ends = np.r_[0,np.cumsum(np.bincount(gtb.astype(np.int64,copy=False),minlength=self.b))]
        self.genes = tuple(tuple(canonical[ends[b]:ends[b+1]][f::3] for f in range(3)) +
                           (canonical[ends[b]:ends[b+1]],) for b in range(self.b))
        self.axes = tuple(np.concatenate([z[f] for z in self.genes]) if self.b else np.empty(0,np.int64) for f in range(4))
        self.prev = np.full(self.b,-1,dtype=np.intp)
        self.next = self.prev.copy()
        chrom = {}
        for i,c in enumerate(obs['bin_chromosomes']):
            chrom.setdefault(c,[]).append(i)
        self.chrom = tuple(np.asarray(x,dtype=np.intp) for x in chrom.values())
        self.bank = []
        self.history = []
        for cid,axis in enumerate(self.chrom):
            self.prev[axis[1:]] = axis[:-1]
            self.next[axis[:-1]] = axis[1:]
            seen = set()
            for length in (2,4,8,16,len(axis)):
                for lo in range(0,len(axis),length):
                    hi = min(len(axis),lo+length)
                    if hi-lo >= 2 and (lo,hi) not in seen:
                        seen.add((lo,hi))
                        self.bank.append((cid,lo,hi,axis[lo:hi]))
            for lo in range(0,len(axis),4):
                z = axis[lo:lo+4]
                if len(z) >= 2:
                    self.history.append((cid,z))
        self.bank.sort(key=lambda w:(w[3][0],w[3][-1]))
        self.history.sort(key=lambda w:w[1][0])


def depth_view(counts, mask, genes, mem):
    n = len(counts)
    depth = mem.new(n,np.float64,0)
    assayed = mem.new(n,np.int64,0)
    for sl in blocks(n):
        ll = np.zeros(sl.stop-sl.start,np.float64)
        aa = np.zeros(len(ll),np.int64)
        for gc in blocks(len(genes),COL):
            ix = genes[gc]
            ok = mask[sl,ix]
            ll += np.sum(counts[sl,ix],where=ok,axis=1,dtype=np.float64)
            aa += ok.sum(axis=1)
        depth[sl],assayed[sl] = ll,aa
    return depth,assayed


def fit_q(counts, mask, genes, depth, ref, train, q, support):
    ll, aa = depth
    for gc in blocks(len(genes),COL):
        ix = genes[gc]
        t = np.zeros(len(ix),np.float64)
        r = t.copy()
        m = np.zeros(len(ix),np.int64)
        nr = m.copy()
        for sl in blocks(len(counts)):
            okrow = (ll[sl]>0) & train[sl]
            if not okrow.any():
                continue
            ids = np.flatnonzero(okrow)+sl.start
            ok = mask[ids[:,None],ix]
            x = np.where(ok,counts[ids[:,None],ix],0).astype(np.float64)
            x *= (aa[ids]/ll[ids])[:,None]
            t += x.sum(axis=0)
            m += ok.sum(axis=0)
            fr = ref[ids]
            r += np.sum(x,axis=0,where=fr[:,None])
            nr += np.sum(ok,axis=0,where=fr[:,None])
        q[ix] = np.where(nr>0,(1+r)/(1+nr),(1+t)/(1+m))
        support[ix] = nr


def aggregate_views(counts, mask, genome, f, depth, q, mem):
    y = mem.new((len(counts),genome.b),np.float32)
    ll,_ = depth
    for sl in blocks(len(counts)):
        qsum = np.zeros(sl.stop-sl.start,np.float64)
        for gc in blocks(len(genome.axes[f]),COL):
            ix = genome.axes[f][gc]
            qsum += np.sum(q[ix][None,:]*mask[sl,ix],axis=1)
        lp = np.divide(ll[sl],qsum,out=np.zeros_like(qsum),where=qsum>0)
        for j,views in enumerate(genome.genes):
            ix = views[f]
            ok = mask[sl,ix]
            x = np.sum(counts[sl,ix],where=ok,axis=1,dtype=np.float64)
            e = lp*np.sum(q[ix][None,:]*ok,axis=1)
            a = np.clip(np.log2((x+2)/(e+2)),-2,2)
            y[sl,j] = np.where((ll[sl]>0)&ok.any(axis=1),a,np.nan)
    return y


def genomic(y, genome, mem):
    out = mem.new(y.shape,np.float32)
    for sl in blocks(len(y)):
        for cs in blocks(genome.b,COL):
            a = y[sl,cs].astype(np.float64)
            z = 2*a
            w = np.full(a.shape,2.,dtype=np.float64)
            for axis in (genome.prev,genome.next):
                j = axis[cs]
                v = y[sl,np.maximum(j,0)]
                ok = (j>=0)&np.isfinite(v)
                z += np.where(ok,v,0.)
                w += ok
            out[sl,cs] = z/w
    return out


def minbins(size):
    return max(2,(size+1)//2)


def interval(y, rows, ix, need):
    count = np.zeros(len(rows),np.int64)
    total = np.zeros(len(rows),np.float64)
    for cs in blocks(len(ix),COL):
        z = y[rows[:,None],ix[cs]]
        ok = np.isfinite(z)
        total += np.sum(z,where=ok,axis=1,dtype=np.float64)
        count += ok.sum(axis=1)
    return np.divide(total,count,out=np.full(len(rows),np.nan),where=count>=need)


def interval_summary(y, rows, ix, need):
    n = 0
    total = ss = 0.
    for sl in blocks(len(rows)):
        v = interval(y,rows[sl],ix,need)
        v = v[np.isfinite(v)]
        n += len(v)
        total += v.sum(dtype=np.float64)
        ss += np.dot(v,v)
    return n,total,ss


def callable_counts(y, mem):
    out = mem.new(len(y),np.int64,0)
    for sl in blocks(len(y)):
        a = np.zeros(sl.stop-sl.start,np.int64)
        for cs in blocks(y.shape[1],COL):
            a += np.isfinite(y[sl,cs]).sum(axis=1)
        out[sl] = a
    return out


def reference(obs, genome, dd, train, mem, reference_arm=None):
    x,m = obs['counts'],obs['count_mask']
    has_supplied = reference_arm == 'supplied'
    r = mem.new(len(x),bool,False)
    if reference_arm != 'inferred':
        supplied = obs['reference_mask']
        for sl in blocks(len(x),SCAN):
            # Inspect flags only at fit indices, before testing usable D depth.
            fit_ids = np.flatnonzero(train[sl]) + sl.start
            flagged = fit_ids[supplied[fit_ids]]
            if flagged.size:
                has_supplied = True
                r[flagged] = dd[0][flagged]>0
    q = np.ones(x.shape[1],np.float64)
    support = np.zeros(len(q),np.int64)
    fit_q(x,m,genome.axes[0],dd,r,train,q,support)
    if genome.b < 2:
        return r,q,support,has_supplied
    pilot = aggregate_views(x,m,genome,0,dd,q,mem)
    smooth = genomic(pilot,genome,mem)
    burden = mem.new(len(x),np.float64)
    for sl in blocks(len(x)):
        n = np.zeros(sl.stop-sl.start,np.int64)
        var = np.zeros(len(n),np.float64)
        for cs in blocks(genome.b,COL):
            z = smooth[sl,cs].astype(np.float64)
            ok = np.isfinite(z)
            n += ok.sum(axis=1)
            var += np.sum(z*z,where=ok,axis=1,dtype=np.float64)
        burden[sl] = np.sqrt(np.divide(var,n,out=np.full(len(n),np.nan),where=n>=2))
    del smooth
    if has_supplied:
        rr = mem.indices(len(x),lambda sl:r[sl]&np.isfinite(burden[sl]))
        if len(rr)>=6:
            mid = median_column(mem,rr,burden)
            cap = mid+max(.25,3*1.4826*median_column(mem,rr,burden,mid))
            for sl in blocks(len(x),SCAN):
                r[sl] &= ~(burden[sl]>cap)
    else:
        pos = sum(np.count_nonzero(train[sl]&(dd[0][sl]>0)) for sl in blocks(len(x),SCAN))
        quiet = mem.indices(len(x),lambda sl:train[sl]&(burden[sl]<=.20))
        distinguish = set()
        if len(quiet)>=max(4,min(24,(pos+9)//10)):
            other = mem.indices(len(x),lambda sl:train[sl]&(dd[0][sl]>0)&~(burden[sl]<=.20))
            for ch,_,_,ix in genome.bank:
                if ch in distinguish:
                    continue
                n,a,_ = interval_summary(pilot,quiet,ix,minbins(len(ix)))
                p,b,_ = interval_summary(pilot,other,ix,minbins(len(ix)))
                if n>=4 and p>=4 and abs(a/n)<=.12 and abs(a/n-b/p)>=.25:
                    distinguish.add(ch)
                    if len(distinguish)==2:
                        r[quiet] = True
                        break
    return r,q,support,has_supplied


def spatial_validity(obs,mem):
    xy = obs['coordinates']
    ok = mem.new(len(xy),bool)
    explicit = obs.get('spatial_valid_mask')
    for sl in blocks(len(xy),SCAN):
        z = np.isfinite(xy[sl]).all(axis=1)
        ok[sl] = z if explicit is None else z & explicit[sl]
    return ok


def split_mask(obs, mem, valid, order, fold):
    train = mem.new(len(valid),bool,True)
    if fold is not None:
        xy = obs['coordinates']
        # Define the split before doing any fitted scaling, by contiguous rank blocks.
        for lo,hi in runs_of(order,obs['section_ids']):
            for want in (True,False):
                p = mem.indices(hi-lo,lambda sl:valid[order[lo+sl.start:lo+sl.stop]]==want)
                ids = mem.new(len(p),mem.idx)
                for sl in blocks(len(p),SCAN):
                    ids[sl] = order[lo+p[sl]]
                if want:
                    ids = ordered(mem,ids,(xy[:,0],xy[:,1]))
                a,b = len(ids)*fold//5,len(ids)*(fold+1)//5
                for sl in blocks(b-a,SCAN):
                    train[ids[a+sl.start:a+sl.stop]] = False
    return train


def spread_bits(x):
    x = (x | x<<8) & 0x00ff00ff
    x = (x | x<<4) & 0x0f0f0f0f
    x = (x | x<<2) & 0x33333333
    return (x | x<<1) & 0x55555555


def geometry(obs, mem, valid, order, train):
    xy = obs['coordinates']
    section = mem.new(len(xy),mem.idx)
    u = mem.new((len(xy),2),np.float64,0)
    morton = mem.new(len(xy),np.uint64,2**32)
    ns = 0
    for lo,hi in runs_of(order,obs['section_ids']):
        p = mem.indices(hi-lo,lambda sl:(valid & train)[order[lo+sl.start:lo+sl.stop]] if not len(valid) else
                        valid[order[lo+sl.start:lo+sl.stop]] & train[order[lo+sl.start:lo+sl.stop]])
        ids = mem.new(len(p),mem.idx)
        for sl in blocks(len(p),SCAN):
            ids[sl] = order[lo+p[sl]]
        med = np.zeros(2)
        span = np.ones(2)
        if len(ids):
            for c in range(2):
                med[c] = median_column(mem,ids,xy[:,c])
                low,high = np.inf,-np.inf
                for sl in blocks(len(ids),SCAN):
                    v = xy[ids[sl],c]
                    low,high = min(low,float(v.min())),max(high,float(v.max()))
                span[c] = high-low
        else:
            span[:] = 0
        for sl in blocks(hi-lo,SCAN):
            rr = order[lo+sl.start:lo+sl.stop]
            section[rr] = ns
            rr = rr[valid[rr]]
            z = np.clip(np.divide(xy[rr]-med,span,out=np.zeros((len(rr),2)),where=span>0),-1,1)
            u[rr] = z
            ix = np.floor(65535*(z+1)/2).astype(np.uint32)
            morton[rr] = spread_bits(ix[:,0]) | (spread_bits(ix[:,1])<<1)
        ns += 1
    return section,u,morton,ns


def patch_features(obs, mem, train, mode):
    rgb,xy = obs['image_rgb'],obs['image_coordinates']
    n = len(xy)
    if mode=='off' or not bool(obs['image_available']):
        return None,None
    result = mem.new((n,18),np.float64,0)
    ok = mem.new(n,bool,False)
    h,w = rgb.shape[:2]
    direction = np.array([.65,.70,.29]); direction /= np.linalg.norm(direction)
    for sl in blocks(n,SCAN):
        rr = xy[sl]
        centers = np.floor(rr+.5)
        valid = obs['image_mask'][sl] & np.isfinite(centers).all(axis=1)
        valid &= (centers[:,0]>=0)&(centers[:,0]<w)&(centers[:,1]>=0)&(centers[:,1]<h)
        for j in np.flatnonzero(valid):
            a,b = centers[j].astype(np.intp)
            f = []
            for r in (5,12):
                od = -np.log((rgb[max(0,b-r):b+r+1,max(0,a-r):a+r+1].astype(np.float64)+1)/256)
                tissue = od.mean(axis=2)>.10
                if tissue.size<16 or tissue.sum()<8:
                    break
                p = od @ direction
                v = np.abs(p[:,1:]-p[:,:-1])[tissue[:,1:]&tissue[:,:-1]]
                g = np.abs(p[1:,:]-p[:-1,:])[tissue[1:,:]&tissue[:-1,:]]
                if len(v)+len(g)==0:
                    break
                z,t = od[tissue],p[tissue]
                f.extend([*z.mean(axis=0),*z.std(axis=0),t.mean(),t.std(),(v.sum()+g.sum())/(len(v)+len(g))])
            if len(f)==18:
                i = sl.start+j
                result[i] = f
                ok[i] = True
    ids = mem.indices(n,lambda sl:ok[sl]&train[sl])
    if not len(ids):
        return None,None
    med = np.array([median_column(mem,ids,result[:,c]) for c in range(18)])
    scale = np.maximum(.05,1.4826*np.array([median_column(mem,ids,result[:,c],med[c]) for c in range(18)]))
    all_valid = mem.indices(n,lambda sl:ok[sl])
    for sl in blocks(len(all_valid)):
        ii = all_valid[sl]
        result[ii] = np.clip((result[ii]-med)/scale,-3,3)/3
    if mode=='shuffle' and len(ids)>1:
        # Deterministic permutation of valid training descriptors with fixed masks.
        tmp = mem.new((len(ids),18),np.float64)
        for sl in blocks(len(ids)):
            j = (np.arange(sl.start,sl.stop)+max(1,len(ids)//2))%len(ids)
            tmp[sl] = result[ids[j]]
        for sl in blocks(len(ids)):
            result[ids[sl]] = tmp[sl]
    return result,ok


def graph(mem, eligible, train, valid, section, u, morton, dsk, dbins, images, mode, kind, ref=None):
    n = len(eligible)
    pool = mem.indices(n,lambda sl:eligible[sl]&valid[sl]&train[sl])
    centers = mem.indices(n,lambda sl:eligible[sl]&valid[sl])
    if not len(pool) or len(centers)<2:
        diagnostic('intervention',kind,selected=0,eligible=0,changed=0)
        return None
    group = section
    if ref is not None:
        group = mem.new(n,np.int64)
        for sl in blocks(n,SCAN):
            group[sl] = 2*section[sl].astype(np.int64)+ref[sl]
    order = ordered(mem,pool,(group,morton))
    dt = np.dtype([('g',np.int64),('m',np.uint64),('i',mem.idx)])
    keys = mem.new(len(order),dt)
    for sl in blocks(len(order),SCAN):
        rr = order[sl]
        keys[sl] = (0,0,0)
        keys['g'][sl],keys['m'][sl],keys['i'][sl] = group[rr],morton[rr],rr
    dest = weight = None
    des,pvalid = images
    offset = np.arange(-24,24)
    usable = affected = changed = 0
    for sl in blocks(len(centers)):
        rr = centers[sl]
        query = np.empty(len(rr),dtype=dt)
        query['g'],query['m'],query['i'] = group[rr],morton[rr],rr
        j = np.searchsorted(keys,query)[:,None]+offset+(train[rr,None]&(offset>=0))
        jj = order[np.clip(j,0,len(order)-1)]
        ok = (j>=0)&(j<len(order))&(group[jj]==group[rr,None])
        molecular = np.sum((dsk[jj]-dsk[rr,None])**2,axis=2)
        molecular *= (dbins[jj]>0)&(dbins[rr,None]>0)
        ok &= molecular<=1
        count = np.count_nonzero(ok.any(axis=1))
        usable += count
        if not count:
            continue
        d0 = np.sum((u[jj]-u[rr,None])**2,axis=2)+molecular
        d = d0.copy()
        if des is not None:
            d += .75*np.sum((des[jj]-des[rr,None])**2,axis=2)/18*(pvalid[jj]&pvalid[rr,None])
        base = np.lexsort((jj,np.where(ok,d0,np.inf)),axis=1)[:,:12]
        rank = base if mode=='edge-only' or des is None else np.lexsort((jj,np.where(ok,d,np.inf)),axis=1)[:,:12]
        keep = np.take_along_axis(ok,rank,axis=1)
        chosen = np.where(keep,np.take_along_axis(jj,rank,axis=1),-1)
        if dest is None:
            dest = mem.new((n,12),mem.idx,-1)
            weight = mem.new((n,12),np.float32,0)
        dest[rr] = chosen
        weight[rr] = np.where(keep,np.exp(-np.take_along_axis(d,rank,axis=1)),0)
        img = (keep & (np.take_along_axis(d-d0,rank,axis=1)>0)).any(axis=1)
        old = np.where(np.take_along_axis(ok,base,axis=1),np.take_along_axis(jj,base,axis=1),-1)
        affected += np.count_nonzero(img)
        changed += np.count_nonzero(img | (np.sort(chosen,axis=1)!=np.sort(old,axis=1)).any(axis=1))
    diagnostic('intervention',kind,selected=int(affected),eligible=int(usable),changed=int(changed))
    return (dest,weight) if dest is not None else None


def local(z, rows, cs, edges, radius, alpha):
    own = z[rows,cs].astype(np.float64)
    if edges is None:
        return own
    ids,weights = edges
    jj = ids[rows,:radius]
    w = weights[rows,:radius].astype(np.float64)[:,:,None]
    a = z[np.maximum(jj,0),cs]
    ok = (jj[:,:,None]>=0)&np.isfinite(a)
    den = np.sum(w*ok,axis=1)
    num = np.sum(np.where(ok,a,0)*w,axis=1)
    avg = np.divide(num,den,out=own.copy(),where=den>0)
    return (1-alpha)*own+alpha*avg


def sketch(z, mem, edges=None, radius=0):
    out = mem.new((len(z),24),np.float64)
    for sl in blocks(len(z)):
        a = np.zeros((sl.stop-sl.start,24),np.float64)
        n = np.zeros(a.shape,np.int64)
        for cs in blocks(z.shape[1],COL):
            v = local(z,sl,cs,edges,radius,.40)
            j = np.arange(cs.start,cs.stop)
            v *= np.where((j//24)%2,-1,1)
            for c in range(24):
                vv = v[:,j%24==c]
                ok = np.isfinite(vv)
                a[:,c] += np.sum(vv,where=ok,axis=1,dtype=np.float64)
                n[:,c] += ok.sum(axis=1)
        out[sl] = np.clip(a/np.sqrt(np.maximum(n,1)),-2,2)/(2*np.sqrt(24))
    return out


def means(mem, rows, labels, k, x, geo):
    mu = np.zeros((k,24),np.float64)
    cnt = np.zeros(k,np.int64)
    loc = None
    if geo is not None:
        sec,u,valid,ns = geo
        loc = mem.new((ns,k,3),np.float64,0)
    for sl in blocks(len(rows),SCAN):
        rr,ll = rows[sl],labels[sl]
        np.add.at(mu,ll,x[rr])
        np.add.at(cnt,ll,1)
        if loc is not None:
            ok = valid[rr]
            ri,li = rr[ok],ll[ok]
            vals = np.empty((len(ri),3))
            vals[:,:2] = .5*u[ri]
            vals[:,2] = 1
            np.add.at(loc,(sec[ri],li),vals)
    mu /= np.maximum(cnt[:,None],1)
    if loc is not None:
        for sl in blocks(len(loc),SCAN):
            loc[sl,:,:2] /= np.maximum(loc[sl,:,2,None],1)
    return mu,loc,cnt


def costs(rows, x, geo, model, seed=None):
    mu,loc,_ = model
    features = x[rows]
    cost = np.sum((features[:,None,:]-mu[None,:,:])**2,axis=2)
    if loc is not None:
        sec,u,valid,_ = geo
        a = loc[sec[rows]]
        loccost = np.sum((.5*u[rows,None,:]-a[:,:,:2])**2,axis=2)+.05*(a[:,:,2]==0)
        cost += loccost*valid[rows,None]
    if seed is not None:
        extra = np.sum((features-x[seed])**2,axis=1)
        if loc is not None:
            same = (sec[rows]==sec[seed]) & valid[seed]
            origin = np.where(same[:,None],.5*u[seed],0.)
            extra += valid[rows]*(np.sum((.5*u[rows]-origin)**2,axis=1)+.05*~same)
        cost = np.column_stack((cost,extra))
    return cost


def score(mem, rows, labels, k, common, geo):
    m = means(mem,rows,labels,k,common,geo)
    total = 0.
    for sl in blocks(len(rows)):
        d = costs(rows[sl],common,geo,m)
        total += d[np.arange(len(d)),labels[sl]].sum(dtype=np.float64)
    return total/len(rows)+.05*(k-1)


def fusion(mem,rows,common,z,edges,geo):
    n = len(rows)
    cap = min(12,max(1,n//4))
    key = (np.inf,0,0)
    best = None
    starts = surviving = 0
    for radius in (4,12):
        x = sketch(z,mem,edges,radius) if edges is not None else common
        warm = mem.new(n,np.int32,0)
        for nominal in range(1,cap+1):
            starts += 1
            k = 1 if nominal==1 else wk
            model = means(mem,rows,warm,k,x,geo)
            seed = None
            if nominal>1:
                far = -1.
                for sl in blocks(n):
                    d = costs(rows[sl],x,geo,model)
                    v = d[np.arange(len(d)),warm[sl]]
                    j = int(np.argmax(v))
                    if v[j]>far:
                        seed,far = int(rows[sl][j]),float(v[j])
            low = np.inf
            wnew = mem.new(n,np.int32)
            old = warm if nominal==1 else None
            can_select = False
            for _ in range(8):
                current = mem.new(n,np.int32)
                cnt = np.zeros(k+(seed is not None),np.int64)
                for sl in blocks(n):
                    p = np.argmin(costs(rows[sl],x,geo,model,seed),axis=1)
                    current[sl] = p
                    cnt += np.bincount(p,minlength=len(cnt))
                keep = np.flatnonzero(cnt)
                k = len(keep)
                if k<len(cnt):
                    lut = np.cumsum(cnt>0)-1
                    for sl in blocks(n,SCAN):
                        current[sl] = lut[current[sl]]
                value = score(mem,rows,current,k,common,geo)
                if value<low:
                    for sl in blocks(n,SCAN):
                        wnew[sl] = current[sl]
                    low,wk = value,k
                eligible = np.min(cnt[keep])>=4
                can_select |= eligible
                if eligible and (value,k,radius)<key:
                    if best is None:
                        best = mem.new(n,np.int32)
                    for sl in blocks(n,SCAN):
                        best[sl] = current[sl]
                    key = value,k,radius
                same = old is not None and all(np.array_equal(old[sl],current[sl]) for sl in blocks(n,SCAN))
                if same:
                    break
                old,seed = current,None
                model = means(mem,rows,current,k,x,geo)
            warm = wnew
            surviving += can_select
        del x
    diagnostic('branch_coverage',3,selected=int(surviving),eligible=int(starts))
    return best,key[2]


def tree(mem,rows,common,z,genome):
    n = len(rows)
    cap = min(12,max(1,n//4))
    bank = genome.bank
    if len(bank)>64:
        bank = [bank[j*(len(bank)-1)//63] for j in range(64)]
    labels = mem.new(n,np.int32,0)
    best = mem.new(n,np.int32,0)
    best_score = score(mem,rows,labels,1,common,None)
    attempted = adopted = 0
    for k in range(1,cap):
        attempted += 1
        gain = 0.
        decision = None
        for leaf in range(k):
            subset = mem.indices(n,lambda sl:labels[sl]==leaf)
            if len(subset)<8:
                continue
            for _,_,_,ix in bank:
                v = mem.new(len(subset),np.float64)
                for sl in blocks(len(subset)):
                    v[sl] = interval(z,rows[subset[sl]],ix,minbins(len(ix)))
                defined = mem.indices(len(v),lambda sl:np.isfinite(v[sl]))
                if len(defined)<8:
                    continue
                order = ordered(mem,defined,(v,))
                for frac in (.25,.50,.75):
                    pos = max(1,min(len(order)-1,int(frac*len(order))))
                    a,b = v[order[pos-1]],v[order[pos]]
                    if a==b:
                        continue
                    cut = a+(b-a)/2
                    if cut>=b:  # retain the intended closed-left gap in float64
                        cut = a
                    left = right = 0
                    ls = rs = 0.
                    for sl in blocks(len(order),SCAN):
                        vals = v[order[sl]]
                        low = vals<=cut
                        left += int(low.sum())
                        right += int((~low).sum())
                        ls += np.sum(vals,where=low,dtype=np.float64)
                        rs += np.sum(vals,where=~low,dtype=np.float64)
                    missing_left = left>=right
                    miss = len(subset)-left-right
                    if min(left+miss*missing_left,right+miss*(not missing_left))<4:
                        continue
                    # Between-child SSE reduction, avoiding cancellation at zero.
                    improvement = (left*right/(left+right)/len(subset))*(ls/left-rs/right)**2
                    if improvement>gain:
                        gain,decision = improvement,(leaf,ix,cut,missing_left)
        if decision is None:
            break
        adopted += 1
        leaf,ix,cut,ml = decision
        subset = mem.indices(n,lambda sl:labels[sl]==leaf)
        # Left retains the existing leaf creation ID; right appends a leaf.
        for sl in blocks(len(subset)):
            ii = subset[sl]
            v = interval(z,rows[ii],ix,minbins(len(ix)))
            labels[ii[np.where(np.isfinite(v),v>cut,not ml)]] = k
        value = score(mem,rows,labels,k+1,common,None)
        if value<best_score:
            for sl in blocks(n,SCAN):
                best[sl] = labels[sl]
            best_score = value
    diagnostic('intervention',4,eligible=cap-1,selected=attempted,changed=adopted)
    return best,0


def profile(y, rows):
    b = y.shape[1]
    p = np.full(b,np.nan)
    for cs in blocks(b,COL):
        n = np.zeros(cs.stop-cs.start,np.int64)
        x = np.zeros(len(n),np.float64)
        for sl in blocks(len(rows)):
            a = y[rows[sl],cs]
            ok = np.isfinite(a)
            n += ok.sum(axis=0)
            x += np.sum(a,where=ok,axis=0,dtype=np.float64)
        p[cs] = np.divide(x,n,out=np.full(len(n),np.nan),where=n>=2)
    return p


def lock_windows(pa,pb,genome):
    v = pa-pb
    rank = []
    for j,(ch,lo,hi,bins) in enumerate(genome.bank):
        ix = bins[np.isfinite(v[bins])]
        need = minbins(hi-lo)
        if len(ix)>=need:
            delta = float(v[ix].mean())
            if abs(delta)>=.12:
                rank.append((-abs(delta),j,ch,lo,hi,ix,need,1 if delta>0 else -1))
    rank.sort(key=lambda a:a[:2])
    chosen = []
    for _,_,ch,a,b,ix,need,sign in rank:
        if not any(ch==g and a<hi and lo<b for g,lo,hi,*_ in chosen):
            chosen.append((ch,a,b,ix,need,sign))
            if len(chosen)==2:
                break
    return [(ix,need,sign) for _,_,_,ix,need,sign in chosen]


def arm_stats(v, rows, ix, need):
    n,s,ss = interval_summary(v,rows,ix,need)
    return (n,s/n,max(0.,(ss-s*s/n)/(n-1)) if n>1 else 0.) if n else (0,0.,0.)


def v_adjacent(v, rows, ix, need):
    totals = np.zeros(len(ix),np.float64)
    counts = np.zeros(len(ix),np.int64)
    for sl in blocks(len(rows)):
        rr = rows[sl]
        keep = np.isfinite(interval(v,rr,ix,need))
        for cs in blocks(len(ix),COL):
            a = v[rr[keep,None],ix[cs]]
            ok = np.isfinite(a)
            totals[cs] += np.sum(a,where=ok,axis=0,dtype=np.float64)
            counts[cs] += ok.sum(axis=0)
    return np.divide(totals,counts,out=np.full(len(ix),np.nan),where=counts>=2)


def reference_halves(v, rr, n, ix, need):
    if n<6:
        return 0.
    pos = 0
    sums = np.zeros(2)
    for sl in blocks(len(rr)):
        z = interval(v,rr[sl],ix,need)
        z = z[np.isfinite(z)]
        cut = max(0,min(len(z),n//2-pos))
        sums[0] += z[:cut].sum(dtype=np.float64)
        sums[1] += z[cut:].sum(dtype=np.float64)
        pos += len(z)
    return abs(sums[0]/(n//2)-sums[1]/(n-n//2))


def verify(v, a, b, rr, windows, genome, real):
    result = []
    for ix,need,sign in windows:
        na,ma,va = arm_stats(v,a,ix,need)
        nb,mb,vb = arm_stats(v,b,ix,need) if real else (0,0.,0.)
        if na<3 or (real and nb<3):
            continue
        nr = nb if b is rr else interval_summary(v,rr,ix,need)[0]
        threshold = max(.18,2*np.sqrt(va/min(na,12)+(vb/min(nb,12) if real else 0.)),reference_halves(v,rr,nr,ix,need))
        margin = sign*(ma-mb)-threshold
        if margin<=0:
            continue
        d = v_adjacent(v,a,ix,need)
        if real:
            d -= v_adjacent(v,b,ix,need)
        good = sign*d>.10
        if np.any(good[:-1]&good[1:]&(genome.next[ix[:-1]]==ix[1:])):
            result.append((ix,need,sign,float(margin)))
    return result


def boundaries(d, proposed, rr, genome, mem):
    k = max((int(proposed[sl].max(initial=-1)) for sl in blocks(len(proposed),SCAN)),default=-1)+1
    groups = [mem.indices(len(d),lambda sl:proposed[sl]==i) for i in range(k)]
    p = [profile(d,r) for r in groups]
    p.append(profile(d,rr) if len(rr) else np.zeros(genome.b))
    windows = {(a,b):lock_windows(p[a],p[b],genome) for a in range(k) for b in range(a+1,k+1)}
    return groups,p,windows


def confirmation(v, proposed, rr, genome, mem, groups, profiles, windows):
    k = len(groups)
    passed = {}
    for (a,b),w in windows.items():
        passed[a,b] = verify(v,groups[a],rr if b==k else groups[b],rr,w,genome,b!=k or bool(len(rr)))
    def distinct(a,b):
        return bool(passed[min(a,b),max(a,b)])
    admitted = [a for a in range(k) if passed[a,k] and (len(rr) or any(distinct(a,b) for b in range(k) if a!=b))]
    admitted.sort(key=lambda a:(-max(z[3] for z in passed[a,k]),int(groups[a][0])))
    reps = []
    members = []
    owner = np.full(k+1,-1,np.int32)
    for a in admitted:
        if all(distinct(a,b) for b in reps):
            owner[a] = len(reps)
            reps.append(a)
            members.append([a])
            continue
        for j,b in enumerate(reps):
            if any(distinct(a,c) for c in members[j]):
                continue
            dif = profiles[a]-profiles[b]
            dif = dif[np.isfinite(dif)]
            if len(dif)>=2 and np.sqrt(np.mean(dif*dif))<=.20:
                owner[a] = j
                members[j].append(a)
                break
    labels = mem.new(len(v),np.int32)
    changed = selected = eligible = 0
    for sl in blocks(len(v),SCAN):
        old = proposed[sl]
        labels[sl] = owner[old]
        now = labels[sl]
        selected += np.count_nonzero(now>=0)
        eligible += np.count_nonzero(old>=0)
        if reps:
            chosen = np.asarray(reps)[np.maximum(now,0)]
            changed += np.count_nonzero((old>=0)&((now<0)|(chosen!=old)))
        else:
            changed += np.count_nonzero(old>=0)
    diagnostic('intervention',5,selected=int(selected),eligible=int(eligible),changed=int(changed))
    return labels,reps,passed


def pooled_windows(d, labels, reps, passed, old_background, rr, mem):
    p = [profile(d,mem.indices(len(d),lambda sl:labels[sl]==j)) for j in range(len(reps))]
    p.append(profile(d,rr) if len(rr) else np.zeros(d.shape[1]))
    orig = reps+[old_background]
    pool = {}
    for a in range(len(reps)):
        for b in range(a+1,len(orig)):
            ar,br = orig[a],orig[b]
            result = []
            for ix,need,sign,_ in passed[min(ar,br),max(ar,br)]:
                if ar>br:
                    sign = -sign
                delta = p[a][ix]-p[b][ix]
                ok = np.isfinite(delta)
                if ok.sum()>=need and sign*delta[ok].mean()>=.12:
                    result.append((ix[ok],need))
            pool[a,b] = result
    return p,pool


def pair_vote(d,rows,pa,pb,windows,all_bins=False):
    if all_bins:
        ix = np.flatnonzero(np.isfinite(pa)&np.isfinite(pb))
        n = np.zeros(len(rows),np.int64)
        val = np.zeros(len(rows),np.float64)
        for cs in blocks(len(ix),COL):
            j = ix[cs]
            v = d[rows[:,None],j].astype(np.float64)
            ok = np.isfinite(v)
            n += ok.sum(axis=1)
            val += np.sum(((v-pb[j])**2-(v-pa[j])**2)/16,where=ok,axis=1)
        return np.divide(val,n,out=np.full(len(rows),np.nan),where=n>=2)
    accum = np.zeros(len(rows),np.float64)
    count = np.zeros(len(rows),np.int64)
    for ix,need in windows:
        n = np.zeros(len(rows),np.int64)
        y = np.zeros(len(rows),np.float64)
        a,b = y.copy(),y.copy()
        for cs in blocks(len(ix),COL):
            j = ix[cs]
            v = d[rows[:,None],j]
            ok = np.isfinite(v)
            n += ok.sum(axis=1)
            y += np.sum(v,where=ok,axis=1,dtype=np.float64)
            a += np.sum(np.broadcast_to(pa[j],v.shape),where=ok,axis=1,dtype=np.float64)
            b += np.sum(np.broadcast_to(pb[j],v.shape),where=ok,axis=1,dtype=np.float64)
        yes = n>=need
        count += yes
        accum += np.divide((y-b)**2-(y-a)**2,16.*n*n,out=np.zeros(len(n)),where=yes)
    return np.divide(accum,count,out=np.full(len(rows),np.nan),where=count>0)


def sole(alive):
    return np.where(alive.sum(axis=1)==1,np.argmax(alive,axis=1),-1)


def reassign(d, rows, confirmed, edges, radius, prof, windows, mem, comparator_pair=None, query=None):
    n = len(d)
    k = len(prof)-1
    output = mem.new(n,np.int32,-1)
    changed = used = 0
    for sl in blocks(len(rows)):
        rr = rows[sl]
        h = np.zeros((len(rr),k),np.float64)
        if edges is not None and radius:
            dest,w = edges
            jj = dest[rr,:radius]
            weight = w[rr,:radius].astype(np.float64)
            ll = np.where(jj>=0,confirmed[np.maximum(jj,0)],-1)
            for j in range(k):
                h[:,j] = (weight*(ll==j)).sum(axis=1)
            h /= np.where(h.sum(axis=1)>0,h.sum(axis=1),1.)[:,None]
        alive = np.column_stack([pair_vote(d,rr,prof[a],prof[k],windows[a,k])>.005 for a in range(k)])
        dna = alive.copy()
        for a in range(k):
            for b in range(a+1,k):
                vote = pair_vote(d,rr,prof[a],prof[b],windows[a,b])
                if comparator_pair==(a,b):
                    take = query[rr]
                    vote[take] = pair_vote(d,rr[take],prof[a],prof[b],windows[a,b],all_bins=True)
                adj = vote+.08*(h[:,a]-h[:,b])
                alive[:,a] &= (vote>-.04)&(adj>.01)
                alive[:,b] &= (vote<.04)&(adj<-.01)
                dna[:,a] &= vote>.01
                dna[:,b] &= vote<-.01
        output[rr] = sole(alive)
        used += np.count_nonzero(np.any(h>0,axis=1))
        changed += np.count_nonzero(sole(dna)!=output[rr])
    diagnostic('intervention',6,selected=int(used),eligible=len(rows),changed=int(changed))
    return output


def compact(labels,k):
    first = np.full(k,len(labels),np.int64)
    for sl in blocks(len(labels),SCAN):
        p = np.flatnonzero(labels[sl]>=0)
        np.minimum.at(first,labels[sl][p],p+sl.start)
    order = np.argsort(first,kind='stable')
    order = order[first[order]<len(labels)]
    lut = np.full(k+1,-1,np.int32)
    lut[order] = np.arange(len(order),dtype=np.int32)
    for sl in blocks(len(labels),SCAN):
        labels[sl] = lut[labels[sl]]
    return len(order)


def historical_score(z,sigma):
    c = np.arange(9,dtype=np.float64)
    p = np.array([.50,.65,.80,.95,1.])[:,None,None]
    offset = (np.arange(-30,31,dtype=np.float64)/10)[None,:,None]
    mu = np.clip(np.log2(np.maximum(.125,(2*(1-p)+p*c)/2))+offset,-4,4)
    baselines = np.array([2.,4.])
    strength = np.array([1.,2.])
    prior = -strength[:,None,None]*np.abs(c-baselines[:,None])[None,:,:]
    prior -= logsumexp(prior,axis=2,keepdims=True)
    accum = np.zeros((2,2,2,5,61),np.float64)
    for i,(v,s) in enumerate(zip(z,sigma)):
        log_normal = -.5*((v-mu)/s)**2 - np.log(s*np.sqrt(2*np.pi))
        acc = logsumexp(log_normal[None,None]+prior[:,:,None,None,:],axis=-1)
        accum[i%2] += acc
    grids = np.concatenate((accum.sum(axis=0,keepdims=True),accum),axis=0)
    ell = logsumexp(grids,axis=(-2,-1))-np.log(5*61)
    ell = ell[:,:,1]-ell[:,:,0]
    if np.std(z)<=.12 or np.any(ell==0) or not (np.all(ell>0) or np.all(ell<0)) or np.any(np.abs(ell[0])<=np.log(.65/.35)):
        return np.float32(.5)
    logodds = ell[0,np.argmin(np.abs(ell[0]))]
    score32 = np.float32(1/(1+np.exp(-np.clip(logodds,-4,4))))
    if np.float32(.35)<=score32<=np.float32(.65):
        return np.float32(.5)
    return score32


def history(h, labels, k, rr, genome, mem, train):
    score = np.full(k,np.nan,np.float32)
    if len(rr)<3:
        return score
    rstats = [arm_stats(h,rr,ix,minbins(len(ix))) for _,ix in genome.history]
    for j in range(k):
        rows = mem.indices(len(h),lambda sl:(labels[sl]==j)&train[sl])
        if len(rows)<3:
            continue
        z = []; sd = []; chrom = set()
        for (c,ix),(p,b,vb) in zip(genome.history,rstats):
            if p<3:
                continue
            n,a,va = arm_stats(h,rows,ix,minbins(len(ix)))
            if n>=3:
                z.append(a-b)
                sd.append(max(.15,np.sqrt(va/min(n,12)+vb/min(p,12))))
                chrom.add(c)
        if len(z)>=6 and len(chrom)>=2:
            score[j] = historical_score(z,sd)
    return score


def run(obs, mem, args):
    x,m = obs['counts'],obs['count_mask']
    n,g = x.shape
    genome = Genome(obs)
    valid = spatial_validity(obs,mem)
    order = ordered(mem,mem.indices(n),(obs['section_ids'],))
    train = split_mask(obs,mem,valid,order,args.holdout_fold)
    section,u,morton,ns = geometry(obs,mem,valid,order,train)
    del order
    dd = depth_view(x,m,genome.axes[0],mem)
    arm = getattr(args,'holdout_reference_arm',None) if args.holdout_fold is not None else None
    ref,q,support,supplied = reference(obs,genome,dd,train,mem,reference_arm=arm)
    # R is now frozen; neither V, H nor full depths were computed above.
    fit_q(x,m,genome.axes[0],dd,ref,train,q,support)
    d = aggregate_views(x,m,genome,0,dd,q,mem)
    del dd
    gd = genomic(d,genome,mem)
    common = sketch(gd,mem)
    nb = callable_counts(d,mem)
    screen = mem.new(n,bool)
    for sl in blocks(n,SCAN):
        screen[sl] = (nb[sl]>=2)&~ref[sl]
    fit = mem.indices(n,lambda sl:screen[sl]&train[sl])
    proposed = mem.new(n,np.int32,-1)
    confirmed = mem.new(n,np.int32,-1)
    labels = mem.new(n,np.int32,-1)
    trace = supplied and n<=1024
    def report(stage,a):
        if trace:
            print('[bioalgo-partition] '+json.dumps({'stage':stage,'labels':a.astype(np.int32).tolist()},separators=(',',':')))
    report('screen',screen)
    images = patch_features(obs,mem,train,args.image_mode)
    edges = None
    radius = 0
    if len(fit)>=4:
        if args.partition_alternative:
            proposal,radius = tree(mem,fit,common,gd,genome)
            diagnostic('intervention',1,selected=0,eligible=0,changed=0)
        else:
            edges = graph(mem,screen,train,valid,section,u,morton,common,nb,images,args.image_mode,1)
            proposal,radius = fusion(mem,fit,common,gd,edges,(section,u,valid,ns))
        if proposal is not None:
            for sl in blocks(len(fit),SCAN):
                proposed[fit[sl]] = proposal[sl]
    else:
        diagnostic('intervention',1,selected=0,eligible=0,changed=0)
        if args.partition_alternative:
            diagnostic('intervention',4,selected=0,eligible=0,changed=0)
        else:
            diagnostic('branch_coverage',3,selected=0,eligible=0)
    del gd
    report('proposed',proposed)
    rr = ordered(mem,mem.indices(n,lambda sl:ref[sl]),(section,morton))
    groups,profiles,locks = boundaries(d,proposed,rr,genome,mem)
    dv = depth_view(x,m,genome.axes[1],mem)
    fit_q(x,m,genome.axes[1],dv,ref,train,q,support)
    if groups:
        v = aggregate_views(x,m,genome,1,dv,q,mem)
        confirmed,reps,passed = confirmation(v,proposed,rr,genome,mem,groups,profiles,locks)
        del v
    else:
        reps,passed = [],{}
        diagnostic('intervention',5,selected=0,eligible=0,changed=0)
    del dv
    report('confirmed',confirmed)
    pair = tuple(args.all_bin_pair) if args.all_bin_pair is not None else None
    windows = {}
    if reps:
        prof,windows = pooled_windows(d,confirmed,reps,passed,len(groups),rr,mem)
    if pair is not None and (pair not in windows or pair[1]>=len(reps) or not windows[pair]):
        raise ValueError('All-bin comparison requires a retained training clone pair (confirmed IDs in increasing order).')
    if reps:
        query = None
        if pair is not None:
            query = mem.new(n,bool)
            for sl in blocks(n,SCAN):
                query[sl] = ~train[sl]
        labels = reassign(d,mem.indices(n,lambda sl:screen[sl]),confirmed,edges,radius,prof,windows,mem,pair,query)
    else:
        diagnostic('intervention',6,selected=0,eligible=int(sum(np.count_nonzero(screen[sl]) for sl in blocks(n,SCAN))),changed=0)
    k = compact(labels,len(reps))
    del d,edges,proposed,confirmed,groups,profiles,locks,passed,fit,screen
    dh = depth_view(x,m,genome.axes[2],mem)
    fit_q(x,m,genome.axes[2],dh,ref,train,q,support)
    scores = np.full(k,np.nan,np.float32)
    if k and len(rr)>=3:
        h = aggregate_views(x,m,genome,2,dh,q,mem)
        scores = history(h,labels,k,rr,genome,mem,train)
        del h
    del dh
    df = depth_view(x,m,genome.axes[3],mem)
    f = aggregate_views(x,m,genome,3,df,q,mem)
    z = genomic(f,genome,mem)
    del f
    full = mem.new(n,bool)
    for sl in blocks(n,SCAN):
        full[sl] = df[0][sl]>0
    del df
    # This graph is a different eligible population and does not feed labels.
    all_rows = mem.new(n,bool,True)
    spatial = graph(mem,full,all_rows,valid,section,u,morton,common,nb,images,args.image_mode,2,ref)
    cna = mem.new(z.shape,np.float32)
    mask = mem.new(z.shape,bool)
    for sl in blocks(n):
        for cs in blocks(genome.b,COL):
            c = local(z,sl,cs,spatial,12,.25)
            cna[sl,cs] = c
            mask[sl,cs] = np.isfinite(c)
    return dict(relative_cna=cna,callable_mask=mask,clone_labels=labels,normal_reference_mask=ref,
                wgd_clone_ids=np.arange(k,dtype=np.int32),wgd_score=scores)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--input',required=True)
    cli.add_argument('--output',required=True)
    cli.add_argument('--partition-alternative',action='store_true')
    cli.add_argument('--image-mode',choices=('aligned','off','shuffle','edge-only'),default='aligned')
    cli.add_argument('--holdout-fold',type=int,choices=range(5))
    cli.add_argument('--holdout-reference-arm',choices=('supplied','inferred'),
                     help='Fix the calibration arm before a holdout run; default uses training flags only.')
    cli.add_argument('--all-bin-pair',type=int,nargs=2,metavar=('A','B'))
    args = cli.parse_args()
    if args.holdout_reference_arm is not None and args.holdout_fold is None:
        cli.error('--holdout-reference-arm requires --holdout-fold')
    if args.all_bin_pair is not None and args.holdout_fold is None:
        cli.error('--all-bin-pair is only for a frozen-training holdout comparison')
    with tempfile.TemporaryDirectory(prefix='bioalgo-') as directory:
        obs,mem = observe(args.input,directory)
        predictions = run(obs,mem,args)
        with open(args.output,'wb') as stream:
            np.savez_compressed(stream,**predictions)


if __name__=='__main__':
    main()

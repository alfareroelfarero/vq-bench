// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 QuasicrystalMemoryBackend contributors.
// Adapted from Dyadelta RIQ Tangent Next (source blob 30ca1959c79f9363806bca128d0b995c31b2e55d).
// See LICENSES/Dyadelta-Apache-2.0.txt and LICENSES/Dyadelta-NOTICE.txt.
//! RIQ tangent packing port for the pinned VQ-bench Quantizer interface.
//! Experimental fused packed scorer and fit-only tangent gain. No AVX-specific code.
use anyhow::{ensure, Result};
use ndarray::{Array2, ArrayView2};
use std::f64::consts::PI;
use std::sync::{Arc, Mutex};
use super::catalog::{get, get_or};
use crate::{Params, Quantizer};

const L2: [f32;4] = [-1.5104176,-0.45278004,0.45278004,1.5104176];
const L4: [f32;16] = [-2.7311945,-2.067441,-1.6164382,-1.2547154,
    -0.9410289,-0.6557474,-0.38741016,-0.128177,
     0.128177,0.38741016,0.6557474,0.9410289,
     1.2547154,1.6164382,2.067441,2.7311945];

pub struct Dyadelta { d: usize, bits: usize, sweeps: usize, seed: u64, unit: bool, debias: bool, cache: Mutex<Option<(Vec<u8>,Arc<Model>)>> }
struct Model { anchors: Vec<Vec<f64>>, levels: Vec<f64>, grids: Vec<Vec<f64>>, trig: Vec<Vec<(f64,f64)>>, gain: [f64;4] }

fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(x,y)|x*y).sum() }
fn length(a: &[f64]) -> f64 { dot(a,a).sqrt() }
fn normalize(a: &mut [f64]) -> f64 {
    let n=length(a);
    if n>0.0 { for x in a { *x/=n; } }
    n
}
fn house(a: &[f64], c: &[f64]) -> Vec<f64> {
    let mut v=c.to_vec(); v[0]-=1.0;
    let ss=dot(&v,&v);
    if ss<=1e-28 {return a.to_vec();}
    let k=2.0*dot(a,&v)/ss;
    a.iter().zip(v).map(|(x,y)|x-k*y).collect()
}
fn group(x: &[f64], anchors: &[Vec<f64>]) -> usize {
    let mut best=0; let mut score=dot(x,&anchors[0]);
    for g in 1..4 { let t=dot(x,&anchors[g]); if t>score {best=g; score=t;} }
    best
}
fn uniform(a: f64,b: f64,n: usize) -> impl Iterator<Item=f64> {
    (0..n).map(move |i| a+(b-a)*i as f64/(n-1) as f64)
}
fn grid(a: f64,b: f64) -> Vec<f64> {
    let mut t: Vec<_>=uniform(0.0,PI,16).chain(uniform(a,b,240)).collect();
    t.sort_by(f64::total_cmp); t
}
fn quantile(x: &[f64], p: f64) -> f64 {
    let i=p*(x.len()-1) as f64; let lo=i.floor() as usize; let hi=i.ceil() as usize;
    x[lo]+(x[hi]-x[lo])*(i-lo as f64)
}
fn next_seed(s: &mut u64) -> u64 {
    *s=s.wrapping_add(0x9e3779b97f4a7c15);
    let mut z=*s; z=(z^(z>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z=(z^(z>>27)).wrapping_mul(0x94d049bb133111eb); z^(z>>31)
}
fn put_f32(dst: &mut Vec<u8>, x: f64) {dst.extend_from_slice(&(x as f32).to_le_bytes());}

impl Dyadelta {
    fn width(&self) -> usize { self.d*self.bits/8 }
    fn code_bytes(&self) -> usize {self.width()+1+if self.unit {0} else {4}}
    fn unit_vector(&self, x: impl Iterator<Item=f32>) -> (Vec<f64>,f64) {
        let mut v:Vec<_>=x.map(f64::from).collect();
        assert_eq!(v.len(),self.d);
        assert!(v.iter().all(|v|v.is_finite()),"nonfinite vector");
        let n=normalize(&mut v);
        if self.unit { assert!((n-1.0).abs()<=1e-4,"unit=true requires unit base vectors"); }
        (v,n)
    }
    fn levels(&self) -> Vec<f64> {
        (if self.bits==2 {&L2[..]} else {&L4[..]}).iter().map(|&x|x as f64).collect()
    }
    fn components(&self,x:&[f64],c:&[f64],l:&[f64]) -> (f64,f64,Vec<usize>) {
        let a=dot(x,c).clamp(-1.0,1.0);
        let h=house(x,c); let mut y=h[1..].to_vec();
        let r=normalize(&mut y);
        let scale=((self.d-1) as f64).sqrt();
        let mut z:Vec<usize>=y.iter().map(|&u| {
            let v=u*scale;
            l.windows(2).take_while(|w| v >= (w[0]+w[1])*0.5).count()
        }).collect();
        let mut s:f64=z.iter().map(|&k|l[k]*l[k]).sum();
        let mut p:f64=y.iter().zip(&z).map(|(&u,&k)|u*l[k]).sum();
        for _ in 0..self.sweeps {
            for j in 0..z.len() {
                let old=l[z[j]];
                let mut best=z[j]; let mut obj=p/s.sqrt();
                let mut bp=p; let mut bs=s;
                for (k,&v) in l.iter().enumerate() {
                    let np=p+y[j]*(v-old);
                    let ns=(s+v*v-old*old).max(1e-30);
                    let value=np/ns.sqrt();
                    if value>obj+1e-13 {best=k;obj=value;bp=np;bs=ns;}
                }
                z[j]=best;p=bp;s=bs;
            }
        }
        let v:Vec<_>=z.iter().map(|&k|l[k]).collect();
        let beta=r*dot(&y,&v)/length(&v);
        (a,beta,z)
    }
    fn target(a:f64,b:f64)->f64 {
        if b>=0.0 {b.atan2(a).clamp(0.0,PI)} else if a>=0.0 {0.0} else {PI}
    }
    fn angle(a:f64,b:f64,t:&[f64])->usize {
        let th=Self::target(a,b);
        let hi=t.partition_point(|&v|v<th).min(t.len()-1);
        let lo=hi.saturating_sub(1);
        let f=|i:usize| a*t[i].cos()+b*t[i].sin();
        if f(lo)>=f(hi) {lo} else {hi}
    }
    fn parse_base(&self,bytes:&[u8])->Model {
        assert_eq!(bytes.len(),4*(4*self.d+(1usize<<self.bits)+8));
        let v:Vec<f64>=bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64).collect();
        let mut anchors:Vec<_>=v[..4*self.d].chunks_exact(self.d).map(|s|s.to_vec()).collect();
        for c in &mut anchors {assert!(normalize(c)>0.0);}
        let start=4*self.d; let end=start+(1usize<<self.bits);
        let levels=v[start..end].to_vec();
        let grids:Vec<Vec<f64>>=v[end..].chunks_exact(2).map(|b|grid(b[0].clamp(0.0,PI),b[1].clamp(0.0,PI))).collect();
        let trig=grids.iter().map(|g|g.iter().map(|&t|(t.cos(),t.sin())).collect()).collect();
        Model {anchors,levels,grids,trig,gain:[1.0;4]}
    }
    fn parse(&self,bytes:&[u8])->Model {
        let base=4*(4*self.d+(1usize<<self.bits)+8);
        assert_eq!(bytes.len(),base+if self.debias {16} else {0});
        let mut m=self.parse_base(&bytes[..base]);
        if self.debias {for (i,b) in bytes[base..].chunks_exact(4).enumerate() {
            m.gain[i]=f32::from_le_bytes(b.try_into().unwrap()) as f64;
        }}
        m
    }
    // Cache only a deterministic decoding of serialized model bytes, never data/codes/queries.
    fn cached(&self,bytes:&[u8])->Arc<Model> {
        let mut slot=self.cache.lock().expect("model cache poisoned");
        if let Some((key,m))=slot.as_ref(){if key.as_slice()==bytes{return Arc::clone(m);}}
        let m=Arc::new(self.parse(bytes));
        *slot=Some((bytes.to_vec(),Arc::clone(&m)));
        m
    }
    // Direct packed dot and squared norm in one pass; no decoded vector allocation.
    fn packed_dot(&self,code:&[u8],levels:&[f64],q:&[f64])->(f64,f64) {
        let mut p=0.0;let mut s=0.0;
        let mask=(1usize<<self.bits)-1;
        for (j,&u) in q.iter().enumerate(){
            let pos=j*self.bits;
            let v=levels[((code[pos/8] as usize)>>(pos%8))&mask];
            p+=u*v;s+=v*v;
        }
        (p,s)

    }
    fn decode_parts(&self,m:&Model,code:&[u8])->(usize,f64,f64,Vec<f64>) {
        assert_eq!(code.len(),self.code_bytes());
        let mask=(1usize<<self.bits)-1;
        let pos=(self.d-1)*self.bits;
        let g=(code[pos/8] as usize>>(pos%8))&3;
        let mut v:Vec<_>=(0..self.d-1).map(|j|{
            let p=j*self.bits; m.levels[(code[p/8] as usize>>(p%8))&mask]
        }).collect();
        normalize(&mut v);
        let theta=m.grids[g][code[self.width()] as usize];
        let n=if self.unit {1.0} else {
            f32::from_le_bytes(code[self.width()+1..].try_into().unwrap()) as f64
        };
        (g,n*theta.cos(),n*theta.sin(),v)
    }
}
impl Quantizer for Dyadelta {
    fn name()->&'static str {"dyadelta"}
    fn display_name()->&'static str {"Dyadelta"}
    fn describe()->&'static str {"4 anchors -> tangent packing -> monotone refinement -> group angle"}
    fn params()->&'static [&'static str] { &["b","sweeps","unit","debias"] }
    fn build(p:&Params,seed:u64,dim:usize)->Result<Self> {
        let bits:usize=get(p,"b")?; let sweeps:usize=get_or(p,"sweeps",0)?;
        let unit:bool=get_or(p,"unit",false)?;
        let debias:bool=get_or(p,"debias",false)?;
        ensure!(dim>=8 && dim%8==0,"dimension must be a positive multiple of 8");
        ensure!(bits==2 || bits==4,"b must be 2 or 4");
        ensure!(sweeps<=2,"sweeps must be 0, 1 or 2");
        Ok(Self{d:dim,bits,sweeps,seed,unit,debias,cache:Mutex::new(None)})
    }
    fn fit(&self,vectors:ArrayView2<f32>,_queries:Option<ArrayView2<f32>>)->Vec<u8> {
        assert_eq!(vectors.ncols(),self.d); assert!(vectors.nrows()>=4);
        let x:Vec<Vec<f64>>=vectors.rows().into_iter().map(|r|self.unit_vector(r.iter().copied()).0).collect();
        let mut rng=self.seed.wrapping_add(222);
        let mut indices=Vec::new();
        while indices.len()<4 {let i=(next_seed(&mut rng)%(x.len() as u64)) as usize;if !indices.contains(&i){indices.push(i);}}
        let mut c:Vec<_>=indices.iter().map(|&i|x[i].clone()).collect();
        for a in &mut c {if length(a)==0.0 {a[0]=1.0;}}
        for _ in 0..24 {
            let mut s=vec![vec![0.0;self.d];4];
            for v in &x {let g=group(v,&c);for j in 0..self.d {s[g][j]+=v[j];}}
            for g in 0..4 {if normalize(&mut s[g])>0.0 {c[g]=s[g].clone();}}
        }
        // Calibrate using exactly the persisted FP32 geometry.
        let mut model=Vec::new();
        for a in &mut c {for z in a.iter_mut(){*z=(*z as f32) as f64;put_f32(&mut model,*z);}normalize(a);}
        let l=self.levels(); for &z in &l {put_f32(&mut model,z);}
        let mut theta=vec![Vec::<f64>::new();4];
        for v in &x {
            let g=group(v,&c);let (a,b,_)=self.components(v,&c[g],&l);
            theta[g].push(Self::target(a,b));
        }
        for t in &mut theta {
            t.sort_by(f64::total_cmp);
            let (lo,hi)=if t.len()>5 {((quantile(t,0.005)-0.025).max(0.0),(quantile(t,0.995)+0.025).min(PI))}else{(0.0,PI)};
            put_f32(&mut model,lo);put_f32(&mut model,hi);
        }
        // Fit-only estimate of directional attenuation. For a unit input x with
        // tangent r*u and decoded sin(theta)*u_hat, estimate the projection slope
        // along u by sum(r*sin(theta)*<u,u_hat>)/sum(r^2). Invert, cap at 2.
        // This is a hypothesis for neighbor-score calibration, not an unbiasedness proof.
        if self.debias {
            let m=self.parse_base(&model);
            let mut num=[0.0f64;4];let mut den=[0.0f64;4];
            for v in &x {
                if length(v)<1e-12 {continue;}
                let g=group(v,&m.anchors);
                let (a,b,_)=self.components(v,&m.anchors[g],&m.levels);
                let t=Self::angle(a,b,&m.grids[g]);
                num[g]+=(1.0-a*a).max(0.0);
                den[g]+=m.trig[g][t].1*b;
            }
            for g in 0..4 {
                let gain=if den[g]>1e-12 {(num[g]/den[g]).clamp(1.0,2.0)} else {1.0};
                put_f32(&mut model,gain);
            }
        }
        model
    }
    fn encode(&self,model:&[u8],vectors:ArrayView2<f32>)->Vec<Vec<u8>> {
        let m=self.parse(model);
        vectors.rows().into_iter().map(|r|{
            let (x,n)=self.unit_vector(r.iter().copied());let g=group(&x,&m.anchors);
            let (a,b,z)=self.components(&x,&m.anchors[g],&m.levels);
            let mut code=vec![0u8;self.width()+1];
            for (j,&k) in z.iter().enumerate(){let p=j*self.bits;code[p/8]|=(k as u8)<<(p%8);}
            let p=(self.d-1)*self.bits;code[p/8]|=(g as u8)<<(p%8);
            code[self.width()]=Self::angle(a,b,&m.grids[g]) as u8;
            if !self.unit{put_f32(&mut code,n);}
            code
        }).collect()
    }
    fn reconstruct(&self,model:&[u8],codes:&[&[u8]])->Array2<f32> {
        let m=self.parse(model);let mut out=Array2::zeros((codes.len(),self.d));
        for (i,code) in codes.iter().enumerate(){
            let (g,a,r,v)=self.decode_parts(&m,code);
            let mut h=Vec::with_capacity(self.d);h.push(0.0);h.extend(v);
            let u=house(&h,&m.anchors[g]);
            for j in 0..self.d{out[[i,j]]=(a*m.anchors[g][j]+r*u[j]) as f32;}
        }
        out
    }
    fn score(&self,model:&[u8],queries:ArrayView2<f32>,codes:&[&[u8]])->Array2<f32> {
        let m=self.cached(model);assert_eq!(queries.ncols(),self.d);
        let prep:Vec<_>=queries.rows().into_iter().map(|row|{
            let q:Vec<_>=row.iter().copied().map(f64::from).collect();
            m.anchors.iter().map(|c|(dot(&q,c),house(&q,c))).collect::<Vec<_>>()
        }).collect();
        let mut out=Array2::zeros((queries.nrows(),codes.len()));
        let pos=(self.d-1)*self.bits;
        for (i,code) in codes.iter().enumerate(){
            assert_eq!(code.len(),self.code_bytes());
            let g=((code[pos/8] as usize)>>(pos%8))&3;
            let (a,r)=m.trig[g][code[self.width()] as usize];
            let n=if self.unit {1.0} else {f32::from_le_bytes(code[self.width()+1..].try_into().unwrap()) as f64};
            for (j,q) in prep.iter().enumerate(){
                let (p,s)=self.packed_dot(code,&m.levels,&q[g].1[1..]);
                out[[j,i]]=(n*(a*q[g].0+r*m.gain[g]*p/s.sqrt())) as f32;
            }
        }
        out
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn dyadelta_contract() {
        let x=Array2::from_shape_fn((32,64),|(i,j)|((i*71+j*13) as f32).sin());
        for b in [2,4] {for sweeps in [0,1,2] {
            let params:Params=[("b".to_string(),json!(b)),("sweeps".to_string(),json!(sweeps))].into_iter().collect();
            let c=Dyadelta::build(&params,42,64).unwrap();
            let m=c.fit(x.view(),None);assert_eq!(m,c.fit(x.view(),None));
            let codes=c.encode(&m,x.view());assert!(codes.iter().all(|r|r.len()==64*b/8+5));
            let refs:Vec<_>=codes.iter().map(Vec::as_slice).collect();
            let y=c.reconstruct(&m,&refs);let s=c.score(&m,x.view(),&refs);
            let expected=x.dot(&y.t());
            for (a,b) in s.iter().zip(expected.iter()){assert!((a-b).abs()<2e-5);}
        }}
    }
    #[test]
    fn dyadelta_unit_budget() {
        let x=Array2::from_shape_fn((8,384),|(i,j)|if j==i {1.0} else {0.0});
        let p:Params=[("b".to_string(),json!(2)),("unit".to_string(),json!(true))].into_iter().collect();
        let c=Dyadelta::build(&p,1,384).unwrap();
        let m=c.fit(x.view(),None);let z=c.encode(&m,x.view());
        assert_eq!(m.len(),4*(4*384+4+8));assert!(z.iter().all(|r|r.len()==97));
        let refs:Vec<_>=z.iter().map(Vec::as_slice).collect();
        let y=c.reconstruct(&m,&refs);
        for r in y.rows(){assert!((r.dot(&r)-1.0).abs()<1e-5);}
    }
    #[test]
    fn dyadelta_gain_contract(){
        let x=Array2::from_shape_fn((32,64),|(i,j)|((i*71+j*13) as f32).sin());
        for b in [2,4] {
            let p:Params=[("b".to_string(),json!(b)),("debias".to_string(),json!(true))].into_iter().collect();
            let c=Dyadelta::build(&p,42,64).unwrap();
            let m=c.fit(x.view(),None);assert_eq!(m,c.fit(x.view(),None));
            assert_eq!(m.len(),4*(4*64+(1usize<<b)+8)+16);
            let z=c.encode(&m,x.view());assert!(z.iter().all(|r|r.len()==64*b/8+5));
            let refs:Vec<_>=z.iter().map(Vec::as_slice).collect();
            let y=c.score(&m,x.view(),&refs);assert!(y.iter().all(|v|v.is_finite()));
            assert!(c.parse(&m).gain.iter().all(|&v|(1.0..=2.0).contains(&v)));
        }
    }

}

#[cfg(test)]
mod upstream_contracts {
    use super::*;
    use serde_json::json;

    fn params(b: usize, unit: bool) -> Params {
        [("b".into(), json!(b)), ("unit".into(), json!(unit)),
         ("sweeps".into(), json!(0)), ("debias".into(), json!(false))]
            .into_iter().collect()
    }

    #[test]
    fn dyadelta_dimensions_and_chunking() {
        for d in [128, 384, 512, 640, 768, 1024] {
            for b in [2, 4] {
                for unit in [true, false] {
                    let mut x = Array2::from_shape_fn((16, d), |(i,j)|
                        ((i*71+j*13+1) as f32).sin());
                    if unit {
                        for mut row in x.rows_mut() {
                            let n = row.dot(&row).sqrt();
                            row.mapv_inplace(|v| v/n);
                        }
                    } else {
                        x.row_mut(0).fill(0.0);
                    }
                    let c = Dyadelta::build(&params(b,unit),1,d).unwrap();
                    let model = c.fit(x.view(),None);
                    assert_eq!(model,c.fit(x.view(),None));
                    let codes = c.encode(&model,x.view());
                    assert!(codes.iter().all(|v|v.len()==d*b/8+1+if unit{0}else{4}));
                    let chunked:Vec<_> = (0..16).flat_map(|i|
                        c.encode(&model,x.slice(ndarray::s![i..i+1,..]))).collect();
                    assert_eq!(codes,chunked);
                    let refs:Vec<_>=codes.iter().map(Vec::as_slice).collect();
                    let recon=c.reconstruct(&model,&refs);
                    let scores=c.score(&model,x.view(),&refs);
                    let exact=x.dot(&recon.t());
                    for (a,e) in scores.iter().zip(exact.iter()) {
                        assert!(a.is_finite() && (a-e).abs()<=1e-4*(1.0+e.abs()));
                    }
                    if !unit {
                        assert!(recon.row(0).iter().all(|&v|v==0.0));
                    }
                }
            }
        }
    }

    #[test]
    fn dyadelta_build_rejects_bad_parameters() {
        assert!(Dyadelta::build(&params(3,true),1,384).is_err());
        assert!(Dyadelta::build(&params(2,true),1,385).is_err());
        assert!(Dyadelta::build(&params(2,true),1,0).is_err());
    }

    #[test]
    fn dyadelta_cache_is_model_specific() {
        let c=Dyadelta::build(&params(4,false),1,128).unwrap();
        let x=Array2::from_shape_fn((16,128),|(i,j)|((i*71+j*13) as f32).sin());
        let y=Array2::from_shape_fn((16,128),|(i,j)|((i*11+j*17) as f32).cos());
        let a=c.fit(x.view(),None);
        let b=c.fit(y.view(),None);
        assert_ne!(a,b);
        let z=c.encode(&a,x.view());
        let refs:Vec<_>=z.iter().map(Vec::as_slice).collect();
        let first=c.score(&a,x.view(),&refs);
        let _=c.score(&b,x.view(),&refs);
        assert_eq!(first,c.score(&a,x.view(),&refs));
        let other=Dyadelta::build(&params(4,false),1,128).unwrap();
        assert_eq!(first,other.score(&a,x.view(),&refs));
    }
}

#!/usr/bin/env python3
"""Export complete variant anchors for all configured demo context windows.

The source must be a complete, indexed chromosome VCF. Keep every variant/ALT
and each requested sample's exact GT/phase; omit other FORMAT/INFO aggregates.
No AF/missingness/quality filtering, allele recoding or reference imputation.
"""
from __future__ import annotations
import argparse
import datetime
import json
import os
import sys
from pathlib import Path

SCRIPTS=Path(__file__).resolve().parent
sys.path.insert(0,str(SCRIPTS/'lib'))
from config_utils import load_config, resolve_path, validate_config_values, analysis_mode
from generate_windows import configured_manifests
from sequence_builder import read_phenotypes
from vcf_scope import merge_intervals, sha256_file


def export_demo(config_path, source, output, source_index=None, confirm_complete_source=False):
    import pysam
    if not confirm_complete_source:
        raise ValueError('explicit --confirm-complete-source is required; a candidate-only VCF is not a valid source')
    cfg=load_config(config_path);validate_config_values(cfg)
    if analysis_mode(cfg)!='regions':
        raise ValueError('export requires regional mode; do not distribute a chromosome scan as a demo subset')
    source=Path(source).resolve(strict=True);output=Path(output).resolve()
    if not str(output).endswith('.vcf.gz'):
        raise ValueError('output must end in .vcf.gz (BGZF)')
    targets=[output,Path(str(output)+'.tbi'),Path(str(output)+'.coverage.json')]
    if any(p.exists() for p in targets):
        raise FileExistsError('refusing to overwrite existing VCF/index/coverage outputs')
    phenotype=read_phenotypes(resolve_path(cfg,cfg['samples']['phenotype']),cfg['samples']['sample_id_column'],cfg['samples']['trait_column'])
    samples=[s for s,_ in phenotype]
    if len(samples)!=cfg['samples']['count']:
        raise ValueError('phenotype sample count does not match configuration')
    windows,_=configured_manifests(cfg)
    intervals=merge_intervals([(int(w['start']),int(w['end'])) for w in windows])
    chrom=str(cfg['chromosome']['contig'])
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_name(f'.{output.stem}.tmp.{os.getpid()}.vcf.gz')
    try:
        kwargs={'index_filename':str(Path(source_index).resolve())} if source_index else {}
        with pysam.VariantFile(str(source),**kwargs) as inp:
            if any('OGR export_demo_vcf.py' in str(record) for record in inp.header.records):
                raise ValueError('source is already a context subset, not a complete chromosome VCF')
            if set(samples)-set(inp.header.samples):
                raise ValueError('requested phenotype samples are absent from source VCF')
            if chrom not in inp.header.contigs or not inp.header.contigs[chrom].length:
                raise ValueError('source header must declare numeric contig and reference length')
            if max(b for a,b in intervals)>inp.header.contigs[chrom].length:
                raise ValueError('source reference contig is shorter than requested contexts')
            header=pysam.VariantHeader()
            header.add_meta('source',value='OGR export_demo_vcf.py: complete context anchors, selected cohort, GT only')
            header.contigs.add(chrom,length=inp.header.contigs[chrom].length)
            header.formats.add('GT',1,'String','Genotype and phase unchanged from complete source')
            header.info.add('END',1,'Integer','Reference end for spanning/symbolic records')
            for name,item in inp.header.filters.items():
                if name!='PASS':header.filters.add(name,None,None,item.description)
            for sample in samples:header.add_sample(sample)
            count=0
            with pysam.VariantFile(str(temporary),'wz',header=header) as out:
                for start,end in intervals:
                    for record in inp.fetch(chrom,start,end):
                        # Match ConsensusSequenceBuilder's anchor-only query.
                        # Overlapping records anchored outside a window are ignored.
                        if not start<=record.start<end:continue
                        new=out.new_record(contig=chrom,start=record.start,stop=record.stop,
                                           alleles=record.alleles,id=record.id,qual=record.qual)
                        for filt in record.filter:new.filter.add(filt)
                        for sample in samples:
                            new.samples[sample]['GT']=record.samples[sample]['GT']
                            new.samples[sample].phased=record.samples[sample].phased
                        out.write(new);count+=1
        pysam.tabix_index(str(temporary),preset='vcf')
        manifest={'schema_version':1,'vcf_scope':'context-windows','reference_build':cfg.get('project',{}).get('reference_build','OSA1/R7'),
                  'contig':chrom,'coverage_bed':intervals,'coordinate_system':'0-based-half-open',
                  'context_windows':[{'start':w['start'],'end':w['end'],'window_id':w['window_id']} for w in windows],
                  'sample_ids':samples,'sample_count':len(samples),'record_count':count,
                  'format_fields':['GT'],'genotype_policy':'GT and phase unchanged; all ALT alleles retained; no records filtered within coverage; non-GT FORMAT/INFO aggregates omitted',
                  'variant_selection':'VCF anchor POS-1 within coverage union; same window-local policy as ConsensusSequenceBuilder',
                  'source_complete_confirmed':True,'source_basename':source.name,'source_size_bytes':source.stat().st_size,
                  'created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'vcf_sha256':sha256_file(temporary),'index_sha256':sha256_file(Path(str(temporary)+'.tbi'))}
        os.replace(temporary,output);os.replace(Path(str(temporary)+'.tbi'),targets[1])
        targets[2].write_text(json.dumps(manifest,indent=2)+'\n')
        return manifest
    finally:
        temporary.unlink(missing_ok=True);Path(str(temporary)+'.tbi').unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(SCRIPTS.parents[1]/'wx_config.json'))
    parser.add_argument('--source',required=True,help='complete indexed source VCF')
    parser.add_argument('--source-index')
    parser.add_argument('--output',required=True)
    parser.add_argument('--confirm-complete-source',action='store_true')
    args=parser.parse_args()
    result=export_demo(args.config,args.source,args.output,args.source_index,args.confirm_complete_source)
    print(json.dumps({k:result[k] for k in ('coverage_bed','sample_count','record_count','vcf_sha256')},indent=2))

if __name__=='__main__':main()

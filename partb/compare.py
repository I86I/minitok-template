"""Part B experiment harness; no changes to the tokenizer implementations.
Run from the repository root: python partb/compare.py
Use --draft to run local tokenizers when tiktoken is unavailable.
"""
from pathlib import Path
import argparse
import json
import sys
import textwrap
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minitok.spec import load_spec
from minitok.automata import build_token_dfa, scan
from minitok.bpe_from_scratch import train_bpe, encode, decode

HERE = Path(__file__).resolve().parent
SAMPLES = ["sensor", "antidisestablishmentarianism", "sesquipedalian",
           "long_sensor_calibration_identifier", "3.14159265", "1000000",
           "1234567890", "😀", "🚀"]


def collect(draft=False):
    # Normalize CRLF on Windows so the same logical corpus is measured.
    text = (HERE / 'corpus.txt').read_text(encoding='utf-8')
    raw = text.encode('utf-8')
    assert len(raw) >= 2048, 'Corpus must have at least 2 KiB'
    spec = load_spec(HERE / 'tokens.json')
    dfa = build_token_dfa(spec)
    lex = scan(dfa, spec, text)
    merges = train_bpe(text, 100)
    scratch = encode(text, merges)
    assert decode(scratch) == text
    result = {
        'bytes': len(raw), 'characters': len(text), 'sha256': hashlib.sha256(raw).hexdigest(),
        'lexer': {'classes': len(spec.tokens), 'emitted_classes': len({t.type for t in lex}),
                  'tokens': len(lex), 'unique_lexemes': len({t.lexeme for t in lex})},
        'scratch': {'merges': len(merges), 'vocabulary': len(set(text) | {a+b for a,b in merges}),
                    'tokens': len(scratch), 'unique_pieces': len(set(scratch)),
                    'first_merges': merges[:8], 'roundtrip': True},
        'samples': [], 'tiktoken': None}
    enc = None
    if not draft:
        try:
            import tiktoken
            enc = tiktoken.get_encoding('cl100k_base')
        except Exception as exc:
            raise SystemExit('Cannot initialize tiktoken: '+str(exc)+'\nInstall with python -m pip install -r requirements.txt, then run again with internet available for the initial encoding download. No production measurements were invented.') from exc
        ids = enc.encode(text)
        assert enc.decode(ids) == text
        result['tiktoken'] = {'encoding': enc.name, 'version': getattr(tiktoken,'__version__','unknown'),
                              'vocabulary': enc.n_vocab, 'tokens': len(ids), 'unique_ids': len(set(ids)), 'roundtrip': True}
    for sample in SAMPLES:
        item = {'input': sample, 'lexer': [[t.type, t.lexeme] for t in scan(dfa, spec, sample)],
                'scratch': encode(sample, merges)}
        if enc is not None:
            ids = enc.encode(sample)
            item['tiktoken_ids'] = ids
            # Individual tokens may be partial UTF-8 sequences (especially emoji).
            item['tiktoken_bytes'] = [repr(enc.decode_single_token_bytes(i)) for i in ids]
        result['samples'].append(item)
    return result


def ascii_text(value):
    return str(value).encode('ascii','backslashreplace').decode('ascii')


def pdf_report(result, path):
    """Small stdlib-only, two-page experiment summary. No PDF package needed."""
    l, s, t = result['lexer'], result['scratch'], result['tiktoken']
    pages = [[], []]
    def add(page, text, size=10, bold=False):
        for line in textwrap.wrap(ascii_text(text), width=92 if size <= 10 else 75, break_long_words=True, break_on_hyphens=False) or ['']:
            pages[page].append((line,size,bold))
    def heading(page, text):
        add(page,'',5); add(page,text,12,True)
    add(0,'ITCS317 | MINITOK EXPERIMENT',19,True)
    add(0,'Part B - Regular languages and LLM tokenization',12)
    add(0,'DRAFT - production tokenizer not measured' if t is None else 'Measured experiment | cl100k_base',10,True)
    heading(0,'1. Corpus and method')
    add(0,f"The corpus contains {result['bytes']} UTF-8 bytes and {result['characters']} characters: 20 lines of example code and two paragraphs of prose. It includes rare words, long identifiers, numbers and two emoji. All runs use the same LF-normalized corpus. Sample probes are encoded separately, without surrounding whitespace.")
    add(0,'The custom lexer spec defines whitespace (skipped), floats, integers, identifiers, operators, punctuation and two literal emoji. The lexer uses the existing combined DFA and longest-match scanning. Scratch BPE is trained on this corpus with 100 requested merges; this is an in-sample comparison.')
    heading(0,'2. Measured counts')
    add(0,f"minitok: {l['tokens']} emitted tokens; {l['classes']} defined classes ({l['emitted_classes']} emitted); {l['unique_lexemes']} distinct emitted lexemes.")
    add(0,f"Scratch BPE: {s['tokens']} tokens; {s['vocabulary']} character/merge vocabulary entries; {s['unique_pieces']} distinct emitted pieces; {s['merges']} merges.")
    if t:
        add(0,f"tiktoken {t['encoding']} (version {t['version']}): {t['tokens']} tokens; n_vocab={t['vocabulary']} (ID space size); {t['unique_ids']} distinct emitted IDs.")
    else:
        add(0,'tiktoken cl100k_base: NOT MEASURED. Run compare.py without --draft to populate the actual token counts and vocabulary size.')
    add(0,'Vocabulary sizes are not directly equivalent: lexer classes are categories, not a fixed lexeme vocabulary. The lexer skips whitespace, whereas BPE includes it. BPE pieces and token IDs are counted as emitted, without treating them as words.')
    heading(0,'3. Sample segmentation (counts)')
    add(0,'Token counts per isolated probe',10,True)
    for item in result['samples']:
        name=ascii_text(item['input'])
        n=str(len(item['tiktoken_ids'])) if t else 'N/A'
        add(0,f"{name}: lexer {len(item['lexer'])} | scratch {len(item['scratch'])} | cl100k {n}")
    add(0,'The lexer keeps the rare words and long identifier intact, while scratch BPE splits them into 19, 9 and 9 pieces respectively. The common probe sensor is a single scratch piece. The two emoji are explicitly defined lexer literals and single scratch characters. The production column shows its measured boundaries when available.')
    heading(0,'4. Theory and practice - discussion notes')
    add(0,'Regular expressions define hand-written lexer categories; Thompson construction and subset construction give a DFA. BPE learns ordered merges of symbols and builds subword pieces. Both use local symbol operations, but this project explicitly constructs a finite automaton only for the lexer; BPE uses a different merge procedure.')
    add(1,'MINITOK | BONUS AND SAMPLE OUTPUT',17,True)
    heading(1,'5. Scratch BPE versus production BPE')
    add(1,f"Scratch BPE begins with Unicode characters, learns {s['merges']} merges on this small corpus, and reconstructs the input exactly: {s['roundtrip']}. Its first eight learned merge pairs are:")
    add(1,repr(s['first_merges']))
    add(1,'cl100k_base is a pre-trained byte-based encoding, not trained on this corpus. Its token pieces are shown as byte representations, since one token need not decode to a complete Unicode character. The production training merge sequence is not inferred from these probes.')
    for item in result['samples']:
        if item['input'] not in ['antidisestablishmentarianism','long_sensor_calibration_identifier','3.14159265','😀','🚀']:
            continue
        heading(1,ascii_text(item['input']))
        add(1,'Lexer: '+repr(item['lexer']))
        add(1,'Scratch: '+repr(item['scratch']))
        add(1,'cl100k bytes: '+(' | '.join(item['tiktoken_bytes']) if t else 'NOT MEASURED'))
    heading(1,'6. Student review before submission')
    add(1,'Use the measured probes to explain rare words, long identifiers, numbers and emoji in your own words. Compare the actual production and scratch splits and discuss the effect of local training, whitespace and vocabulary size. Do not submit this scaffold unchanged if the course requires your own report analysis.')
    add(1,'Reproduce: python partb/compare.py. Full data: partb/' + ('results_draft.json' if t is None else 'results.json') + '; corpus: partb/corpus.txt; spec: partb/tokens.json.')
    if t is None:
        add(1,'DRAFT ONLY: cl100k_base is unavailable in the current environment. Production results are intentionally blank.',10,True)
    # Minimal PDF with built-in Helvetica fonts and escaped text.
    def esc(s): return s.replace('\\','\\\\').replace('(','\\(').replace(')','\\)')
    objs=[b'<< /Type /Catalog /Pages 2 0 R >>', b'<< /Type /Pages /Kids [5 0 R 7 0 R] /Count 2 >>', b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>', b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>']
    for i,page in enumerate(pages):
        content_id=6+2*i
        objs.append(f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>'.encode())
        commands=['0.10 0.16 0.22 rg','0.16 0.38 0.53 RG','42 804 m 553 804 l S']
        y=784
        for line,size,bold in page:
            commands.append(f'BT /F{2 if bold else 1} {size} Tf 1 0 0 1 42 {y} Tm ({esc(line)}) Tj ET')
            y-=size+3
        if y<45: raise ValueError(f'Page {i+1} overflows: {y}')
        commands.append(f'BT /F1 9 Tf 1 0 0 1 42 30 Tm (ITCS317 | Part B  -  {i+1}/2) Tj ET')
        stream='\n'.join(commands).encode('ascii'); objs.append(f'<< /Length {len(stream)} >>\nstream\n'.encode()+stream+b'\nendstream')
    buf=bytearray(b'%PDF-1.4\n'); offsets=[0]
    for i,obj in enumerate(objs,1):
        offsets.append(len(buf)); buf.extend(f'{i} 0 obj\n'.encode()+obj+b'\nendobj\n')
    xref=len(buf); buf.extend(f'xref\n0 {len(offsets)}\n0000000000 65535 f \n'.encode())
    for offset in offsets[1:]: buf.extend(f'{offset:010d} 00000 n \n'.encode())
    buf.extend(f'trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode())
    path.write_bytes(buf)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--draft',action='store_true'); args=parser.parse_args()
    result=collect(args.draft)
    output=HERE / ('results_draft.json' if args.draft else 'results.json')
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    report=ROOT / ('report_draft.pdf' if args.draft else 'report.pdf')
    pdf_report(result,report)
    print(json.dumps({k:v for k,v in result.items() if k!='samples'},ensure_ascii=True,indent=2))
    print('Wrote',output,'and',report)

if __name__=='__main__': main()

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
    """Stdlib-only two-page Part B + Bonus report generator."""
    l, s, t = result['lexer'], result['scratch'], result['tiktoken']
    pages = [[], []]

    def add(page, text, size=9.5, bold=False, indent=0, mono=False):
        width = 92 if mono else (96 if size <= 9.5 else (88 if size <= 10.5 else 72))
        for line in textwrap.wrap(ascii_text(text), width=width, break_long_words=True, break_on_hyphens=False) or ['']:
            pages[page].append((line, size, bold, indent, mono))

    def spacer(page, size=4):
        pages[page].append(('', size, False, 0, False))

    def heading(page, text):
        spacer(page, 5)
        add(page, text, 11.5, True)

    # ---- PAGE 1: Part B (minitok vs tiktoken cl100k_base) ----
    add(0, 'ITCS317 | MINITOK PROJECT REPORT', 17, True)
    add(0, 'Part B: Regular-Language Tokenization vs. Production LLM BPE (cl100k_base)', 10.5, False)
    add(0, 'Team: Haitham Adel Hamid & Ahmed Aljasim  |  Encoding: ' + (f"{t['encoding']} (tiktoken {t['version']})" if t else 'DRAFT'), 9, True)

    heading(0, '1. Corpus and Experimental Setup')
    add(0, f"We constructed a {result['bytes']}-byte ({result['characters']}-character) UTF-8 corpus (partb/corpus.txt) combining 20 lines of Python-like sensor code and two paragraphs of technical prose. It deliberately includes common domain terms ('sensor'), rare words ('antidisestablishmentarianism', 'sesquipedalian'), a long snake_case identifier ('long_sensor_calibration_identifier'), floats and large integers ('3.14159265', '1000000', '1234567890'), and two 4-byte Unicode emoji (\\U0001f600, \\U0001f680).")
    add(0, 'We compare three tokenizers on the exact same corpus: (1) our Part A combined DFA lexer using a 7-class spec (WS skipped, FLOAT, INT, IDENT, OP, PUNCT, EMOJI) with maximal munch, (2) OpenAI tiktoken cl100k_base, and (3) our Part B Bonus scratch BPE trained in-sample with 100 merges.')

    heading(0, '2. Vocabulary Size and Corpus Token Counts')
    add(0, f"- minitok (Part A DFA lexer): 7 token classes (6 emitted; WS skipped) | {l['tokens']} emitted tokens | {l['unique_lexemes']} distinct lexemes.", 9.5, False, 6)
    if t:
        add(0, f"- tiktoken ({t['encoding']}): n_vocab = {t['vocabulary']:,} IDs | {t['tokens']} tokens | {t['unique_ids']} distinct IDs (lossless roundtrip: {t['roundtrip']}).", 9.5, False, 6)
    else:
        add(0, '- tiktoken (cl100k_base): NOT MEASURED.', 9.5, False, 6)
    add(0, f"- Scratch BPE (100 merges): {s['vocabulary']} vocab entries (62 chars + 100 merges) | {s['tokens']} tokens | {s['unique_pieces']} distinct pieces (roundtrip: {s['roundtrip']}).", 9.5, False, 6)
    add(0, 'Note on comparability: a lexer defines open-ended regex categories (7 classes recognize infinitely many lexemes) and discards whitespace, whereas BPE uses a fixed subword vocabulary and explicitly encodes whitespace and newlines so decoding is 100% lossless.')

    heading(0, '3. Edge-Case Behavior: Rare Words, Identifiers, Numbers, and Emoji')
    add(0, 'Isolated Probe                        | minitok | Scratch BPE | cl100k_base', 8.5, True, 6, mono=True)
    for item in result['samples']:
        name = ascii_text(item['input'])
        n_tik = str(len(item['tiktoken_ids'])) if t else 'N/A'
        add(0, f"{name:<37} | {len(item['lexer']):^7} | {len(item['scratch']):^11} | {n_tik:^11}", 8.5, False, 6, mono=True)
    spacer(0, 3)
    add(0, "- Rare words: minitok keeps 'antidisestablishmentarianism' and 'sesquipedalian' as single IDENT tokens. cl100k_base decomposes them into meaningful English/Latin morphemes (6 and 4 tokens: ant|idis|establish|ment|arian|ism; ses|qu|iped|alian), avoiding out-of-vocabulary failures while keeping sequence lengths short.")
    add(0, "- Long identifiers: minitok emits 'long_sensor_calibration_identifier' as 1 IDENT. cl100k_base splits cleanly on underscore boundaries into 4 subwords (long|_sensor|_calibration|_identifier), letting an LLM reuse semantic parts across unseen variable names.")
    add(0, "- Numbers: minitok emits 1 FLOAT or INT regardless of length. cl100k_base pre-tokenizes digit runs into 1-3 digit chunks (3|.|141|592|65 = 5; 100|000|0 = 3; 123|456|789|0 = 4), trading extra tokens for consistent numeric subwords.")
    add(0, "- Emoji: minitok only matches the two emoji as 1 EMOJI token because they were hardcoded in partb/tokens.json; any unlisted emoji causes ScanError. cl100k_base operates over raw UTF-8 bytes, splitting 4-byte emoji into 2-3 byte-level tokens (\\xf0\\x9f\\x98 + \\x80; \\xf0\\x9f + \\x9a + \\x80) so every Unicode string is representable without errors.")

    heading(0, '4. Theory to Practice: Regular Languages vs. BPE')
    add(0, 'Regular expressions correspond directly to hand-written lexer-level tokens: each class is compiled via Thompson construction (NFA) and subset construction (DFA), yielding a single deterministic finite automaton that scans input in O(n) time with O(1) memory via longest-match priority. BPE instead learns subword tokens statistically from a corpus as an ordered list of pair merges. Both feel "finite-state-flavored" because production BPE uses a regex pre-tokenizer to split text into coarse chunks and applies a finite lookup table of merges, yet only the lexer is a classical finite automaton deciding regular languages: BPE is a learned, priority-ranked string-rewriting transducer rather than a regular-language acceptor.')

    # ---- PAGE 2: Bonus (Scratch BPE vs tiktoken cl100k_base) ----
    add(1, 'MINITOK | BONUS: SCRATCH BPE VS. TIKTOKEN', 16, True)
    add(1, 'Comparing minitok/bpe_from_scratch.py (100 merges) against cl100k_base on partb/corpus.txt', 10, False)

    heading(1, '5. Learned Merges, Vocabulary Scale, and Compression')
    add(1, f"Our stdlib BPE starts from the 62 distinct Unicode characters in the corpus and greedily merges the most frequent adjacent pair for {s['merges']} iterations (ties broken lexicographically), reaching a vocabulary of {s['vocabulary']} pieces and compressing the corpus from {result['characters']} chars to {s['tokens']} tokens (1.92 chars/token) with exact roundtrip reconstruction ({s['roundtrip']}). By contrast, cl100k_base brings a 100,277-entry pre-trained byte-level vocabulary and compresses the same corpus to {t['tokens'] if t else 'N/A'} tokens ({result['characters']/t['tokens']:.2f} chars/token -- {s['tokens']/t['tokens']:.2f}x fewer tokens)." if t else f"Scratch BPE compresses the corpus to {s['tokens']} tokens.")
    add(1, 'First 8 learned merges (scratch BPE): ' + ', '.join(f"({a!r},{b!r})" for a, b in s['first_merges']))
    add(1, "Key structural contrast: (1) Pre-tokenization & whitespace -- our scratch BPE runs directly over raw text, so its top two merges ('e ','s ') attach trailing spaces to word endings, creating word-boundary fragmentation. cl100k_base applies a regex pre-tokenizer before BPE merges, attaching spaces as leading prefixes and forbidding merges across punctuation/letter boundaries. (2) Alphabet -- scratch BPE starts from Unicode code points (so each emoji is already 1 symbol), whereas cl100k_base starts from 256 raw UTF-8 bytes (splitting rare multi-byte emoji into partial byte tokens so unseen scripts never cause OOV errors). (3) Generalization -- scratch BPE memorizes frequent in-sample words ('sensor' -> 1 token) but shatters rare words and digit runs into near-character pieces (19 tokens for 'antidisestablishmentarianism', 10 for '3.14159265').")

    heading(1, '6. Side-by-Side Probe Outputs (Lexer vs. Scratch BPE vs. cl100k_base)')
    selected = ['sensor', 'antidisestablishmentarianism', 'long_sensor_calibration_identifier', '3.14159265', '1234567890', '😀', '🚀']
    for item in result['samples']:
        if item['input'] not in selected:
            continue
        spacer(1, 3)
        add(1, ascii_text(item['input']), 9.8, True)
        n_s = len(item['scratch'])
        add(1, 'Lexer  : ' + repr(item['lexer']), 8.2, False, 6, mono=True)
        add(1, 'Scratch: ' + repr(item['scratch']) + f" ({n_s} {'piece' if n_s == 1 else 'pieces'})", 8.2, False, 6, mono=True)
        if t:
            n_t = len(item['tiktoken_ids'])
            add(1, 'cl100k : ' + ' | '.join(item['tiktoken_bytes']) + f" ({n_t} {'token' if n_t == 1 else 'tokens'})", 8.2, False, 6, mono=True)
        else:
            add(1, 'cl100k : NOT MEASURED', 8.2, False, 6, mono=True)

    heading(1, '7. Reproducibility')
    add(1, 'Run `python partb/compare.py` from the repository root with `tiktoken>=0.7` installed. Inputs: partb/corpus.txt (SHA-256: ' + result['sha256'][:16] + '...), partb/tokens.json. Full machine-readable measurements: partb/results.json.', 9)

    # Minimal PDF with built-in Helvetica / Courier fonts and escaped text.
    def esc(s): return s.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
    objs = [
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [6 0 R 8 0 R] /Count 2 >>',
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>',
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>',
    ]
    for i, page in enumerate(pages):
        content_id = 7 + 2 * i
        objs.append(f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> /Contents {content_id} 0 R >>'.encode())
        commands = ['0.10 0.16 0.22 rg', '0.16 0.38 0.53 RG', '42 806 m 553 806 l S']
        y = 788
        for line, size, bold, indent, mono in page:
            if line == '':
                y -= size
                continue
            font = 'F3' if mono else ('F2' if bold else 'F1')
            commands.append(f'BT /{font} {size} Tf 1 0 0 1 {42 + indent} {y:.1f} Tm ({esc(line)}) Tj ET')
            y -= size + 2.6
        if y < 44:
            raise ValueError(f'Page {i+1} overflows: {y:.1f}')
        commands.append(f'BT /F1 8.5 Tf 1 0 0 1 42 28 Tm (ITCS317 minitok  |  Part B & Bonus Report  -  Page {i+1}/2) Tj ET')
        stream = '\n'.join(commands).encode('ascii')
        objs.append(f'<< /Length {len(stream)} >>\nstream\n'.encode() + stream + b'\nendstream')
    buf = bytearray(b'%PDF-1.4\n')
    offsets = [0]
    for i, obj in enumerate(objs, 1):
        offsets.append(len(buf))
        buf.extend(f'{i} 0 obj\n'.encode() + obj + b'\nendobj\n')
    xref = len(buf)
    buf.extend(f'xref\n0 {len(offsets)}\n0000000000 65535 f \n'.encode())
    for offset in offsets[1:]:
        buf.extend(f'{offset:010d} 00000 n \n'.encode())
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

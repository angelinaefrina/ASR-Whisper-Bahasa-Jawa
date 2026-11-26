#!/usr/bin/env python
"""
How to run:
python experiments/demo/app.py            # pretrained / checkpoint default
python experiments/demo/app.py --finetuned checkpoints/finetuning/fold1/lr3e-05_ep3_full_id/best_model
python experiments/demo/app.py --finetuned <user>/<repo-hf-hub> # checkpoint di Hugging Face Hub

"""
from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from pathlib import Path

import gradio as gr
import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "data"))
from normalisasi_teks import normalize  

SAMPLING_RATE = 16_000
DEFAULT_PRETRAINED = "openai/whisper-small"

DEFAULT_FINETUNED = "checkpoints/finetuning/fold1/lr3e-05_ep3_full_id/best_model"
EXAMPLE_SPLIT = REPO_ROOT / "data" / "splits" / "fold1" / "test.csv"
N_EXAMPLES = 12

LANG_CHOICES = {"Jawa (jw)": "jw", "Indonesia (id)": "id", "Deteksi otomatis": None}
DECODING_CHOICES = {"Greedy": 1, "Beam search (5)": 5}

_PIPES: dict[str, object] = {}
_LOCK = threading.Lock()



def resolve_model_ref(ref: str | None) -> str | None:
    """Path lokal (relatif ke root repo) atau id repo Hugging Face Hub."""
    if not ref:
        return None
    p = Path(ref)
    if not p.is_absolute():
        p = REPO_ROOT / p
    if p.exists():
        return str(p)
    if "/" in ref and not ref.startswith((".", "/")) and not Path(ref).suffix and ref.count("/") == 1:
        return ref 
    return None


def get_pipe(model_ref: str, device: str):
    with _LOCK:
        if model_ref not in _PIPES:
            print(f"[load] {model_ref} on {device}", flush=True)
            processor = WhisperProcessor.from_pretrained(model_ref)
            dtype = torch.float16 if device == "cuda" else torch.float32
            model = WhisperForConditionalGeneration.from_pretrained(model_ref, dtype=dtype)
            model.generation_config.forced_decoder_ids = None
            model.eval()
            _PIPES[model_ref] = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                chunk_length_s=30,  
                device=device,
            )
        return _PIPES[model_ref]


def to_mono_16k(sr: int, audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio)
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
    audio = audio.astype(np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SAMPLING_RATE:
        from scipy.signal import resample_poly

        g = math.gcd(sr, SAMPLING_RATE)
        audio = resample_poly(audio, SAMPLING_RATE // g, sr // g).astype(np.float32)
    return audio


def transcribe(model_ref: str, audio: np.ndarray, language: str | None, num_beams: int, device: str) -> tuple[str, float]:
    pipe = get_pipe(model_ref, device)
    gen = {"task": "transcribe", "num_beams": num_beams, "max_new_tokens": 128}
    if language:
        gen["language"] = language
    t0 = time.time()
    with torch.inference_mode():
        out = pipe({"raw": audio, "sampling_rate": SAMPLING_RATE}, generate_kwargs=gen, batch_size=1)
    return out["text"].strip(), time.time() - t0



def load_examples() -> pd.DataFrame:
    if not EXAMPLE_SPLIT.exists():
        return pd.DataFrame()
    df = pd.read_csv(EXAMPLE_SPLIT)
    df = df[df["audio_path"].map(lambda p: isinstance(p, str) and (REPO_ROOT / p).exists())]
    if df.empty:
        return df
    per_speaker = max(1, N_EXAMPLES // df["speaker"].nunique())
    df = df.groupby("speaker").sample(n=per_speaker, random_state=0)
    df["label"] = df.apply(lambda r: f"{r['id']} ({r['speaker']}, {r['topic']}, {r['duration']:.1f} dtk)", axis=1)
    return df.reset_index(drop=True)


def score(reference: str, prediction: str) -> str:
    ref, hyp = normalize(reference or ""), normalize(prediction or "")
    if not ref:
        return ""
    return f"WER {jiwer.wer(ref, hyp):.2%} | CER {jiwer.cer(ref, hyp):.2%}"


def build_app(pretrained_ref: str, finetuned_ref: str | None, finetuned_lang: str, device: str) -> gr.Blocks:
    examples = load_examples()
    ft_status = (f"`{finetuned_ref}` (token bahasa `{finetuned_lang}`)" if finetuned_ref
                 else "**belum tersedia** - jalankan dengan `--finetuned <path atau repo HF>`")

    def on_example(label):
        if not label or examples.empty:
            return None, ""
        row = examples[examples["label"] == label].iloc[0]
        return str(REPO_ROOT / row["audio_path"]), row["text_raw"]

    def run(audio_in, reference, lang_label, decoding_label, normalize_out):
        if audio_in is None:
            raise gr.Error("Unggah atau rekam audio terlebih dahulu.")
        if isinstance(audio_in, str):  
            data, sr = sf.read(audio_in, dtype="float32")
        else:
            sr, data = audio_in
        audio = to_mono_16k(sr, data)
        dur = len(audio) / SAMPLING_RATE
        if dur < 0.3:
            raise gr.Error("Audio terlalu pendek.")
        beams = DECODING_CHOICES[decoding_label]
        post = normalize if normalize_out else (lambda s: s)

        pre_text, pre_t = transcribe(pretrained_ref, audio, LANG_CHOICES[lang_label], beams, device)
        pre_text = post(pre_text)
        if finetuned_ref:
            try:
                ft_text, ft_t = transcribe(finetuned_ref, audio, finetuned_lang, beams, device)
                ft_text = post(ft_text)
                ft_info = f"{ft_t:.1f} dtk"
            except Exception as e:  
                ft_text, ft_info = f"Error memuat model fine-tuned: {e}", "-"
        else:
            ft_text, ft_info = "(model fine-tuned belum dipasang)", "-"

        status = f"Audio {dur:.1f} dtk | pretrained {pre_t:.1f} dtk | fine-tuned {ft_info} | device {device}"
        return pre_text, score(reference, pre_text), ft_text, score(reference, ft_text) if finetuned_ref else "", status

    with gr.Blocks(title="ASR Whisper Bahasa Jawa") as demo:
        gr.Markdown(
            "# ASR Whisper Bahasa Jawa\n"
            "Bandingkan transkripsi **Whisper pretrained (zero-shot)** dengan **Whisper fine-tuned** "
            "pada korpus Bahasa Jawa.\n\n"
            f"- Pretrained: `{pretrained_ref}`\n- Fine-tuned: {ft_status}"
        )
        with gr.Row():
            with gr.Column(scale=3):
                audio = gr.Audio(sources=["upload", "microphone"], type="numpy", label="Audio (unggah / rekam)")
                reference = gr.Textbox(label="Transkripsi referensi (opsional, untuk hitung WER/CER)", lines=2)
            with gr.Column(scale=2):
                example = gr.Dropdown(
                    choices=examples["label"].tolist() if not examples.empty else [],
                    label="Contoh dari test set fold 1 (penutur tidak dilihat saat training)",
                    interactive=not examples.empty,
                )
                lang = gr.Radio(list(LANG_CHOICES), value="Jawa (jw)",
                                label="Token bahasa model pretrained")
                decoding = gr.Radio(list(DECODING_CHOICES), value="Beam search (5)", label="Decoding")
                normalize_out = gr.Checkbox(value=True, label="Normalisasi keluaran (huruf kecil, tanpa tanda baca)")
                button = gr.Button("Transkripsikan", variant="primary")

        with gr.Row():
            with gr.Column():
                pre_out = gr.Textbox(label="Pretrained (zero-shot)", lines=6)
                pre_score = gr.Markdown()
            with gr.Column():
                ft_out = gr.Textbox(label="Fine-tuned", lines=6)
                ft_score = gr.Markdown()
        status = gr.Markdown()

        example.change(on_example, inputs=example, outputs=[audio, reference])
        button.click(run, inputs=[audio, reference, lang, decoding, normalize_out],
                     outputs=[pre_out, pre_score, ft_out, ft_score, status])
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pretrained", default=os.environ.get("PRETRAINED_MODEL", DEFAULT_PRETRAINED))
    p.add_argument("--finetuned", default=os.environ.get("FINETUNED_MODEL", DEFAULT_FINETUNED))
    p.add_argument("--finetuned-language", default=os.environ.get("FINETUNED_LANGUAGE", "id"),
                   help="token bahasa saat training checkpoint (config terbaik C: id)")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--preload", action="store_true", help="muat model saat start, bukan saat klik pertama")
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    finetuned = resolve_model_ref(args.finetuned)
    if args.finetuned and not finetuned:
        print(f"[warn] checkpoint fine-tuned tidak ditemukan: {args.finetuned}; demo jalan dengan pretrained saja.")
    if args.preload:
        get_pipe(args.pretrained, args.device)
        if finetuned:
            get_pipe(finetuned, args.device)

    demo = build_app(args.pretrained, finetuned, args.finetuned_language, args.device)
    demo.queue(default_concurrency_limit=1).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()

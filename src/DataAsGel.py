#!/usr/bin/env python3

import os
import re
import threading
import sys
import re
from tkinter import filedialog
import customtkinter as ctk
from llama_cpp import Llama
from llama_cpp.llama_tokenizer import LlamaTokenizer

script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

def sanitize_filename(title):
    return re.sub(r'[\\/*?:"<>|]', "", title).strip()


ydl_opts = {
    'format': 'wa',
    'postprocessors': [{
        'key': 'FFmpegExtractAudio',
        'preferredcodec': 'm4a',
        'preferredquality': 32,
    }],

    'ignoreerrors': True,
    'outtmpl': '%(id)s.%(ext)s'
}



class Main(ctk.CTk):
    def __init__(self):
        super().__init__()

        url_var = ctk.StringVar(value="https://www.youtube.com/watch?v=5DndgKenkSM")

        self.title("DataAsGel")
        self.geometry("800x800")
        self.minsize(800, 800)

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure((0, 1, 2, 3), weight=1)

        self.label = ctk.CTkLabel(self, text="DataAsGel")
        self.label.grid(row=0, column=0, pady=20)

        self.url_input = ctk.CTkEntry(self, textvariable=url_var, width=400)
        self.url_input.grid(row=1, column=0, padx=10, pady=10)

        self.slide_var = ctk.DoubleVar(value=0.5)

        self.slider = ctk.CTkSlider(self, from_=0, to=2, variable=self.slide_var)
        self.slider.grid(row=2, column=0, pady=10)

        self.bar = ctk.CTkProgressBar(self, width=400)
        self.bar.grid(row=3, column=0, pady=10)
        self.bar.set(0)

        self.model_btn = ctk.CTkButton(
            self, text="Select Model", command=self.select_model
        )
        self.model_btn.grid(row=4, column=0, pady=10)

        self.submit = ctk.CTkButton(self, text="Start", command=lambda: self.start(url_var), state="disabled")
        self.submit.grid(row=5, column=0, pady=20)

        self.summary = ctk.CTkTextbox(
            self, width=400, height=400
        )
        self.summary.grid(row=6, column=0, pady=10, padx=10, sticky="nsew")
        self.summary.insert("0.0", "Not started")

        threading.Thread(target=self.load_models, daemon=True).start()

    def load_models(self):
        self.model_name = "SmolLM-360M.Q3_K_M.gguf"
        self.model_path = "../models/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
        self.update_status("Loading AI models and libraries; please wait")

        self.append_text("Loading the yt-dlp module\n")
        import yt_dlp

        self.append_text("Loading the faster_whisper module\n")
        from faster_whisper import WhisperModel

        self.yt_dlp = yt_dlp

        self.append_text(f"Loading LLM weights: {self.model_name}\n")
        self.llm = Llama(
                model_path=self.model_path,
                n_ctx=16384,
                tokenizer=None,
                flash_attn=False,
                n_threads=6,
                n_gpu_layers=0,
                n_batch=512
        )

        self.llm.chat_format = "chatml"

        self.append_text("Loading whisper weights (base.en)\n")
        self.model = WhisperModel(
            "base.en",
            device="auto",
            compute_type="int16",
            cpu_threads=8,
            num_workers=2,
            download_root="../models/whisper"
        )
        self.update_status("Done loading AI models\n")
        self.after(0, lambda: self.submit.configure(state="normal"))


    def start(self, url_var):
        self.submit.configure(state="disabled")
        threading.Thread(target=self.process, args=(url_var,), daemon=True).start()

    def process(self, url_var):
        try:
            self.update_status("Importing libraries")

            self.update_status("Setting up transcribing model")

            self.set_progress(0.1)
            self.update_status("Download starting")

            url = url_var.get()

            self.video_title = ""

            meta_opts = {
                'quiet': True,
                'writesubtitles': True,
                'writeautomaticsub': True,
                'subtitleslangs': ['en.*']
            }

            with self.yt_dlp.YoutubeDL(meta_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                self.video_title = info.get('title', 'audio_export')
                safe_title = sanitize_filename(self.video_title)
                self.filename = f"{safe_title}.m4a"

                self.description = info.get('description', 'No description available')
                self.channel = info.get('uploader', 'Unknown Channel')
                self.upload_date = info.get('upload_date', 'Unknown Date') # Format: YYYYMMDD
                self.view_count = info.get('view_count', 0)
                self.duration = info.get('duration', 0) # Duration in seconds

                current_opts = ydl_opts.copy()
                current_opts['outtmpl'] = f"{safe_title}.m4a"

                self.update_status(f"Downloading: {safe_title}")


                subs = info.get('subtitles', {})
                auto = info.get('automatic_captions', {})
                has_en_subs = 'en' in subs or 'en' in auto

            full_text = ""
            if has_en_subs:
                self.update_status("Downloading YouTube subtitles")

                sub_opts = {
                    'skip_download': True,
                    'writesubtitles': True,
                    'writeautomaticsub': True,
                    'subtitleslangs': ['en'],
                    'outtmpl': f"{safe_title}.%(ext)s"
                }
                with self.yt_dlp.YoutubeDL(sub_opts) as ydl:
                    ydl.download([url])

                sub_file = f"{safe_title}.en.vtt"
                if os.path.exists(sub_file):
                    with open(sub_file, 'r', encoding='utf-8') as f:
                        full_text = self.clean_subtitles(f.read())
                    os.remove(sub_file)
                self.append_text(full_text[:500] + "...")
            else:
                self.set_progress(0.4)
                self.update_status("No YouTube subtitles found; downloading audio...")
                current_opts = ydl_opts.copy()
                current_opts['outtmpl'] = f"{safe_title}.m4a"
                with self.yt_dlp.YoutubeDL(current_opts) as ydl:
                    ydl.download([url])

                self.set_progress(0.5)
                self.update_status("Transcribing with whisper...")

                segments, info = self.model.transcribe(
                    self.filename,
                    beam_size=1,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=800),
                    word_timestamps=False,
                    condition_on_previous_text=True
                )

                for segment in segments:
                    full_text += segment.text + "\n"
                    self.append_text(segment.text + "\n")

            self.set_progress(0.7)
            self.update_status("Summarizing")

            with open('prompt.txt', 'r', encoding='utf-8') as f:
                template = f.read()

            prompt = template.format(
                title=self.video_title, channel=self.channel,
                date=self.upload_date, description=self.description,
                text=full_text
            )

            self.update_status("")  # clear textbox before streaming

            messages = [
                {"role": "system", "content": "You are a helpful assistant that summarizes video transcripts and provides any required context for understanding."},
                {"role": "user", "content": prompt}
            ]


            stream = self.llm.create_chat_completion(
                messages=messages,
                max_tokens=1024,
                stream=True,
                temperature=0.2,
                repeat_penalty=1.1
            )

            full_summary = []

            for chunk in stream:
                if "choices" in chunk and len(chunk["choices"]) > 0:
                    delta = chunk["choices"][0].get("delta", {})
                    token = delta.get("content", "")
                    if token:
                        full_summary.append(token)
                        self.append_text(token)

            summary = "".join(full_summary)
            self.set_progress(1.0)

            with open("summary.txt", "w", encoding="utf-8") as f:
                f.write(f"--{self.video_title}--\n")
                f.write("=" * 40 + "\n\n")
                f.write(summary)

            # os.startfile("summary.txt", "print")
        except Exception as e:
            self.update_status(f"Error: {e}")
        finally:
            self.after(0, lambda: self.submit.configure(state="normal"))

    def update_status(self, text):
        self.after(0, self._update_status_ui, text)
    
    def _update_status_ui(self, text):
        self.summary.delete("0.0", "end")
        self.summary.insert("0.0", text)

    def set_progress(self, value):
        self.after(0, self.bar.set, value)

    def append_text(self, text):
        self.after(0, self._append_text_ui, text)

    def _append_text_ui(self, text):
        self.summary.insert("end", text)
        self.summary.see("end")

    def select_model(self):
        path = filedialog.askopenfilename(
            title="Select AI model",
            filetypes=[("GGUF Files", "*.gguf")]
        )
        if path:
            self.model_path = path
            self.after(0, lambda: self.submit.configure(state="disabled"))
            threading.Thread(target=self.reload_llm, args=(path,), daemon=True).start()

    def reload_llm(self, path):
        try:
            self.update_status(f"Switchiing model to: {os.path.basename(path)}...")

            self.llm = Llama(
                model_path=path,
                n_ctx=16384,
                tokenizer=None,
                flash_attn=False,
                n_threads=6,
                n_gpu_layers=0,
                n_batch=512
            )

            self.llm.chat_format = "chatml"

            self.append_text(f"\nSuccessfully loaded: {os.path.basename(path)}\n")
            self.after(0, lambda: self.submit.configure(state="normal"))
        except Exception as e:
            self.update_status(f"Failed to load model: {e}")

    def clean_subtitles(self, subtitles):
        text = re.sub(r'WEBVTT|Kind:.*|Language:.*', '', subtitles)
        text = re.sub(r'\d{2}:\d{2}:\d{2}.\d{3} --> \d{2}:\d{2}:\d{2}.\d{3}', '', text)
        text = re.sub(r'<[^>]*>', '', text)
        return ' '.join(text.split())

if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("green")

    app = Main()
    app.mainloop()
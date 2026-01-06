from tkinter import Tk, Text, Entry, Canvas, END, LEFT
from tkinter import messagebox, filedialog
from tkinter import ttk
from PIL import Image, ImageTk
import threading

# optional file readers
import docx
import PyPDF2

# PyTorch + torchvision for local object detection
import torch
from torchvision import models, transforms

import subprocess
subprocess.Popen(["open", "-a", "Ollama"])

# Ollama or local LLM client
try:
    import ollama
    HAS_OLLAMA = True
except Exception:
    HAS_OLLAMA = False

# ----------------------
# Object detection setup
# ----------------------
COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter',
    'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis',
    'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
    'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
    'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog',
    'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table',
    'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
    'teddy bear', 'hair drier', 'toothbrush'
]

# load model once
model = models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()

# image transform
transform = transforms.Compose([transforms.ToTensor()])


# ----------------------
# GenAI App
# ----------------------
class GenAIApp:
    def __init__(self, root):
        self.root = root
        self.root.title("THINKTER")
        self.root.geometry("900x700")

        self.tab_control = ttk.Notebook(root)
        self.tab_txt = ttk.Frame(self.tab_control)
        self.tab_img = ttk.Frame(self.tab_control)
        self.tab_chat = ttk.Frame(self.tab_control)

        self.tab_control.add(self.tab_txt, text='Summarizer')
        self.tab_control.add(self.tab_img, text='Image Analyzer')
        self.tab_control.add(self.tab_chat, text='AI Chat')
        self.tab_control.pack(expand=1, fill='both')

        # Build UI in all tabs
        self.build_summarizer_tab()
        self.build_image_tab()
        self.build_chat_tab()

    # ----------------------
    # Summarizer Tab
    # ----------------------
    def build_summarizer_tab(self):
        frm = ttk.Frame(self.tab_txt)
        frm.pack(fill='both', expand=True, padx=8, pady=8)

        ttk.Label(frm, text='Paste text or upload file to summarize:').pack(anchor='w')
        self.txt_input = Text(frm, height=12)
        self.txt_input.pack(fill='both', expand=False, pady=(0, 8))

        btn_frame = ttk.Frame(frm)
        btn_frame.pack(fill='x', pady=(0, 6))
        ttk.Button(btn_frame, text='Upload File', command=self.upload_file).pack(side=LEFT, padx=4)
        ttk.Button(btn_frame, text='Summarize', command=self.run_summarize).pack(side=LEFT, padx=4)

        ttk.Label(frm, text='Summary:').pack(anchor='w', pady=(8, 0))
        self.txt_summary = Text(frm, height=10)
        self.txt_summary.pack(fill='both', expand=True)

    def upload_file(self):
        path = filedialog.askopenfilename(
            filetypes=[
                ("Text Files", "*.txt"),
                ("PDF Files", "*.pdf"),
                ("Word Files", "*.docx"),
                ("All Files", "*.*")
            ]
        )
        if not path:
            return

        try:
            text_content = ""
            if path.lower().endswith(".txt"):
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text_content = f.read()
            elif path.lower().endswith(".pdf"):
                with open(path, "rb") as f:
                    pdf_reader = PyPDF2.PdfReader(f)
                    for page in pdf_reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text_content += page_text + "\n"
            elif path.lower().endswith(".docx"):
                doc = docx.Document(path)
                for para in doc.paragraphs:
                    text_content += para.text + "\n"
            else:
                messagebox.showerror("Unsupported", "File format not supported.")
                return

            self.txt_input.delete("1.0", END)
            self.txt_input.insert(END, text_content)

        except Exception as e:
            messagebox.showerror("Error", f"Could not read file:\n{e}")

    def run_summarize(self):
        text = self.txt_input.get('1.0', END).strip()
        if not text:
            messagebox.showwarning('No text', 'Paste text to summarize.')
            return

        self.txt_summary.delete('1.0', END)
        self.txt_summary.insert(END, 'Summarizing...')

        def _task():
            s = summarize_text(text)
            self.root.after(0, lambda: self.txt_summary.delete('1.0', END))
            self.root.after(0, lambda: self.txt_summary.insert(END, s))

        threading.Thread(target=_task, daemon=True).start()

    # ----------------------
    # Image Analyzer Tab
    # ----------------------
    def build_image_tab(self):
        frm = ttk.Frame(self.tab_img)
        frm.pack(fill='both', expand=True, padx=8, pady=8)

        ttk.Button(frm, text='Upload Image', command=self.upload_image).pack(pady=6)
        self.canvas = Canvas(frm, width=600, height=350, bg='#ddd')
        self.canvas.pack()

        ttk.Label(frm, text='Detections:').pack(anchor='w', pady=(8, 0))
        self.txt_detections = Text(frm, height=8)
        self.txt_detections.pack(fill='x')

        self.img_tk = None

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            parent=self.root,
            title="Select an image",
            filetypes=[("Image Files", ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.gif"))]
        )
        if not file_path:
            return

        try:
            pil = Image.open(file_path).convert('RGB')
            disp = pil.copy()
            disp.thumbnail((600, 350))
            self.img_tk = ImageTk.PhotoImage(disp)
            self.canvas.delete('all')
            self.canvas.create_image(300, 175, image=self.img_tk)
            self.txt_detections.delete('1.0', END)
            self.txt_detections.insert(END, 'Analyzing image...')
        except Exception as e:
            messagebox.showerror("Error", f"Cannot open image: {e}")
            return

        def _task():
            results = analyze_image_pil(pil)
            lines = [f"{r['label']} (score: {r['score']:.2f})" for r in results]
            self.root.after(0, lambda: self.txt_detections.delete('1.0', END))
            self.root.after(0, lambda: self.txt_detections.insert(END, "\n".join(lines)))

        threading.Thread(target=_task, daemon=True).start()

    # ----------------------
    # AI Chat Tab
    # ----------------------
    def build_chat_tab(self):
        frm = ttk.Frame(self.tab_chat)
        frm.pack(fill='both', expand=True, padx=8, pady=8)

        ttk.Label(frm, text="Ask anything:").pack(anchor='w')
        self.txt_chat_log = Text(frm, height=18)
        self.txt_chat_log.pack(fill='both', expand=True)
        self.entry_chat = Entry(frm)
        self.entry_chat.pack(fill='x', pady=5)
        ttk.Button(frm, text="Send", command=self.run_chat).pack(pady=(0, 6))

    def run_chat(self):
        query = self.entry_chat.get().strip()
        if not query:
            return
        self.txt_chat_log.insert(END, f"You: {query}\n")
        self.entry_chat.delete(0, END)

        def _task():
            reply = chat_with_ai(query)
            self.root.after(0, lambda: self.txt_chat_log.insert(END, f"AI: {reply}\n\n"))

        threading.Thread(target=_task, daemon=True).start()


# ----------------------
# Helper functions
# ----------------------
def summarize_text(text: str) -> str:
    if HAS_OLLAMA:
        try:
            resp = ollama.chat(
                model="llama3.1:8b",
                messages=[{"role": "user", "content": f"Summarize this:\n{text}"}]
            )
            message_obj = resp['message']
            summary_text = getattr(message_obj, 'content', None)
            if summary_text:
                if summary_text.lower().startswith("here's a summary:"):
                    summary_text = summary_text.split(":", 1)[1].strip()
                return summary_text
            return "[No summary returned]"
        except Exception as e:
            return f"Error summarizing: {e}"
    else:
        sentences = text.replace('\r', '').split('.')
        summary = '.'.join([s.strip() for s in sentences[:3] if s.strip()])
        return "FALLBACK SUMMARY:\n\n" + summary


def analyze_image_pil(pil_image, threshold=0.5):
    try:
        img_tensor = transforms.ToTensor()(pil_image).unsqueeze(0)
        with torch.no_grad():
            outputs = model(img_tensor)

        results = []
        for label_idx, score in zip(outputs[0]['labels'], outputs[0]['scores']):
            if score >= threshold:
                label_name = COCO_INSTANCE_CATEGORY_NAMES[label_idx.item()]
                results.append({'label': label_name, 'score': score.item()})

        if not results:
            results = [{'label': 'No confident detections', 'score': 0.0}]
        return results
    except Exception as e:
        return [{'label': 'Error', 'score': 0.0, 'message': str(e)}]


def chat_with_ai(text: str) -> str:
    if HAS_OLLAMA:
        try:
            resp = ollama.chat(model="llama3.1:8b", messages=[{"role": "user", "content": text}])
            message_obj = resp['message']
            return getattr(message_obj, 'content', str(resp))
        except Exception as e:
            return f"Error (model): {e}"
    else:
        return f"[Offline mode] I received: {text[:400]}"


# ----------------------
# MAIN
# ----------------------
if __name__ == "__main__":
    root = Tk()
    app = GenAIApp(root)
    root.mainloop()

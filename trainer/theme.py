import tkinter as tk

BG = "#0e0e10"
PANEL = "#18181b"
FIELD = "#232327"
LOG_BG = "#121214"
FG = "#ececec"
MUTED = "#9a9aa2"
ORANGE = "#ff9f1c"
YELLOW = "#ffd60a"
GREEN = "#06d6a0"
RED = "#ef476f"
BLUE = "#8ab4ff"


def apply_theme(root):
    from tkinter import ttk

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    root.configure(bg=BG)
    style.configure(
        ".",
        background=BG,
        foreground=FG,
        fieldbackground=FIELD,
        bordercolor="#3a3a40",
        lightcolor=PANEL,
        darkcolor=BG,
        troughcolor=FIELD,
        selectbackground=ORANGE,
        selectforeground="#000000",
        insertcolor=FG,
    )
    style.configure("TFrame", background=BG)
    style.configure("TLabel", background=BG, foreground=FG)
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("Head.TLabel", foreground=YELLOW)
    style.configure("TButton", background=FIELD, foreground=FG, padding=(8, 4))
    style.map(
        "TButton",
        background=[("active", ORANGE), ("pressed", ORANGE)],
        foreground=[("active", "#000000")],
    )
    style.configure("Accent.TButton", background=ORANGE, foreground="#000000")
    style.map("Accent.TButton", background=[("active", YELLOW), ("pressed", YELLOW)])
    style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(4, 4, 4, 0))
    style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(14, 6))
    style.map(
        "TNotebook.Tab",
        background=[("selected", ORANGE)],
        foreground=[("selected", "#000000")],
    )
    style.configure("TLabelframe", background=BG, foreground=YELLOW)
    style.configure("TLabelframe.Label", background=BG, foreground=YELLOW)
    style.configure("Horizontal.TScale", troughcolor=FIELD, background=ORANGE)
    style.configure("Horizontal.TProgressbar", troughcolor=FIELD, background=ORANGE)
    style.configure("TCombobox", fieldbackground=FIELD, background=FIELD, foreground=FG, arrowcolor=FG)
    style.map("TCombobox", fieldbackground=[("readonly", FIELD)])
    style.configure("TPanedwindow", background=BG)
    style.configure("TSeparator", background="#3a3a40")
    style.configure("TCheckbutton", background=BG, foreground=FG)
    style.map("TCheckbutton", background=[("active", BG)])
    style.configure("TSpinbox", fieldbackground=FIELD, background=FIELD, foreground=FG, arrowcolor=ORANGE)
    style.configure("TScrollbar", troughcolor=BG, background=FIELD, arrowcolor=ORANGE)


def make_log(parent, height=None):
    kwargs = {"wrap": "word", "bg": LOG_BG, "fg": FG, "insertbackground": FG,
              "padx": 8, "pady": 8, "relief": "flat"}
    if height is not None:
        kwargs["height"] = height
    text = tk.Text(parent, state="disabled", **kwargs)
    for tag, color in (
        ("user", ORANGE),
        ("assistant", FG),
        ("tool", YELLOW),
        ("grade", GREEN),
        ("error", RED),
        ("status", MUTED),
    ):
        text.tag_configure(tag, foreground=color)
    return text


def append_log(text, tag, message):
    text.configure(state="normal")
    text.insert("end", message.rstrip() + "\n\n", tag)
    text.see("end")
    text.configure(state="disabled")


def set_text(text, content):
    text.configure(state="normal")
    text.delete("1.0", "end")
    text.insert("end", content)
    text.configure(state="disabled")

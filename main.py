import tkinter as tk

from trainer.app import TrainerApp


def main():
    root = tk.Tk()
    TrainerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

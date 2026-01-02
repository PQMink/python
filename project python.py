import os
import cv2
import json
import sqlite3
import subprocess
import csv
from pathlib import Path
from tkinter import *
from tkinter import messagebox, filedialog, ttk, simpledialog
from PIL import Image, ImageTk
import time
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
# ================================
# CÁC THƯ MỤC CHÍNH
# ================================
BASE_DIR = Path(__file__).resolve().parent
FACES_DIR = BASE_DIR / "modelface" / "dlieuface"
MODEL_DIR = BASE_DIR / "modelface" / "models"
MODEL_PATH = MODEL_DIR / "lbph_recognizer.yml"
HISTORY_DB = BASE_DIR / "data" / "history.db"

# ================================
# KHỞI TẠO DATABASE LỊCH SỬ
# ================================
def init_history_db():
    HISTORY_DB.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(HISTORY_DB)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS history(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            total INTEGER,
            correct INTEGER,
            wrong INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            duration TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            role TEXT,
            student_id TEXT,
            lecturer_id TEXT,
            password TEXT NOT NULL
        )
    """)
    # Add columns if not exist
    try:
        c.execute("ALTER TABLE users ADD COLUMN role TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        c.execute("ALTER TABLE users ADD COLUMN lecturer_id TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        c.execute("ALTER TABLE history ADD COLUMN duration TEXT")
    except sqlite3.OperationalError:
        pass
    # Add unique indexes
    try:
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_student_id ON users(student_id)")
    except sqlite3.OperationalError:
        pass
    try:
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_lecturer_id ON users(lecturer_id)")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    conn.close()

# ================================
# KẾT NỐI DATABASE
# ================================
def get_db_connection(db_path=None):
    if db_path:
        return sqlite3.connect(db_path)
    return sqlite3.connect(BASE_DIR / "quiz.db")

# ================================
# APP CHÍNH
# ================================
class QuizApp:
    def __init__(self, master):
        init_history_db()

        self.master = master
        self.master.withdraw()  # Ẩn cửa sổ chính ban đầu

        self.logged_in_user = None

        # Tạo cửa sổ đăng nhập
        self.create_login_window()

        # Chờ đăng nhập thành công
        self.master.wait_window(self.login_win)

        if self.logged_in_user is None:
            self.master.destroy()
            return

        # Sau khi đăng nhập, hiển thị giao diện chính
        self.master.deiconify()
        self.create_main_interface()

    def create_login_window(self):
        self.login_win = Toplevel(self.master)
        self.login_win.title("Đăng nhập / Đăng ký")
        self.login_win.geometry("400x300")
        self.login_win.resizable(False, False)

        Label(self.login_win, text="Chào mừng đến với Quizzi", font=("Arial", 16)).pack(pady=20)

        Button(self.login_win, text="Đăng ký tài khoản", command=self.register_account, width=20).pack(pady=10)
        Button(self.login_win, text="Đăng nhập", command=self.login_account, width=20).pack(pady=10)

    def create_main_interface(self):
        self.master.title(f"Quizzi - Đã đăng nhập: {self.logged_in_user}")
        self.master.geometry("900x500")

        # Lấy tên người dùng
        conn = sqlite3.connect(HISTORY_DB)
        c = conn.cursor()
        c.execute("SELECT name FROM users WHERE student_id = ?", (self.logged_in_user,))
        user = c.fetchone()
        conn.close()
        user_name = user[0] if user else "Unknown"

        # Hiển thị thông tin user ở góc trên phải
        Label(self.master, text=f"Đã đăng nhập: {user_name} ({self.logged_in_user})", font=("Arial", 10), fg="blue").place(relx=0.7, rely=0.02)

        Button(self.master, text="Thu thập dữ liệu khuôn mặt",
               command=self.open_collect_data, width=30).pack(pady=10)

        Button(self.master, text="Danh Sách người đã quét ",
               command=self.open_face_list, width=30).pack(pady=10)

        Button(self.master, text="Quản lý câu hỏi thủ công",
             command=self.open_question_form, width=30).pack(pady=10)

        Button(self.master, text="Làm quiz",
             command=self.open_quiz_selection, width=30).pack(pady=10)

        Button(self.master, text="Lịch sử bài đã làm",
               command=self.open_history_window, width=30).pack(pady=10)

        Button(self.master, text="Xem tiến bộ",
               command=self.open_progress_window, width=30).pack(pady=10)

        Button(self.master, text="Đăng xuất tài khoản",
               command=self.logout_account, width=30).pack(pady=10)

        Button(self.master, text="Xóa tài khoản",
               command=self.delete_account, width=30).pack(pady=10)

        Label(self.master, text="Chào mừng bạn đến với ứng dụng tạo đề thi và làm bài kết hợp theo dõi tiến bộ học tập của bản thân", font=("Arial", 12)).pack(pady=20)

        # Trạng thái bài
        self.question_data = []
        self.current_q = 0
        self.correct_count = 0
        self.answer_var = None
        self.radio_buttons = []
        self.answer_col_index = None

        # Camera
        self.cam = None
        self.camera_panel = None
        self.user_confirmed = None
        self.name_label = None

        # Question management
        self.selected_folder = None
        self.DB_PATH = None

    # ================================
    # ĐĂNG KÝ TÀI KHOẢN
    # ================================
    def register_account(self):
        reg_win = Toplevel(self.login_win)
        reg_win.title("Đăng ký tài khoản")
        reg_win.geometry("350x250")

        Label(reg_win, text="Tên:").pack(pady=5)
        name_entry = Entry(reg_win)
        name_entry.pack()

        Label(reg_win, text="Vai trò:").pack(pady=5)
        role_var = StringVar(value="sinh viên")
        role_combo = ttk.Combobox(reg_win, textvariable=role_var, values=["sinh viên", "giảng viên"], state="readonly")
        role_combo.pack()

        id_label = Label(reg_win, text="Mã số sinh viên:")
        id_label.pack(pady=5)
        id_entry = Entry(reg_win)
        id_entry.pack()

        def on_role_change(*args):
            if role_var.get() == "sinh viên":
                id_label.config(text="Mã số sinh viên:")
            else:
                id_label.config(text="Mã giảng viên:")

        role_var.trace("w", on_role_change)

        def register():
            name = name_entry.get().strip()
            role = role_var.get()
            id_value = id_entry.get().strip()
            if not name or not id_value:
                messagebox.showerror("Lỗi", "Vui lòng nhập đầy đủ thông tin!")
                return
            password = id_value  # password là ID
            
            # Kiểm tra xem ID đã tồn tại chưa
            conn = sqlite3.connect(HISTORY_DB)
            c = conn.cursor()
            if role == "sinh viên":
                c.execute("SELECT * FROM users WHERE student_id = ?", (id_value,))
                if c.fetchone():
                    messagebox.showerror("Lỗi", "Mã sinh viên đã được đăng ký. Vui lòng nhập mã số sinh viên khác!")
                    conn.close()
                    return
            else:
                c.execute("SELECT * FROM users WHERE lecturer_id = ?", (id_value,))
                if c.fetchone():
                    messagebox.showerror("Lỗi", "Mã giảng viên đã được đăng ký. Vui lòng nhập mã số giảng viên khác!")
                    conn.close()
                    return
            
            try:
                if role == "sinh viên":
                    c.execute("INSERT INTO users (name, role, student_id, password) VALUES (?, ?, ?, ?)", (name, role, id_value, password))
                else:
                    c.execute("INSERT INTO users (name, role, lecturer_id, password) VALUES (?, ?, ?, ?)", (name, role, id_value, password))
                conn.commit()
                messagebox.showinfo("Thành công", "Đăng ký thành công!")
                reg_win.destroy()
            except sqlite3.IntegrityError:
                messagebox.showerror("Lỗi", f"Mã {role} đã tồn tại!")
            conn.close()

        Button(reg_win, text="Đăng ký", command=register).pack(pady=10)

    # ================================
    # ĐĂNG NHẬP
    # ================================
    def login_account(self):
        login_win = Toplevel(self.login_win)
        login_win.title("Đăng nhập")
        login_win.geometry("350x250")

        Label(login_win, text="Tên:").pack(pady=5)
        name_entry = Entry(login_win)
        name_entry.pack()

        Label(login_win, text="Vai trò:").pack(pady=5)
        role_var = StringVar(value="sinh viên")
        role_combo = ttk.Combobox(login_win, textvariable=role_var, values=["sinh viên", "giảng viên"], state="readonly")
        role_combo.pack()

        id_label = Label(login_win, text="Mã số sinh viên:")
        id_label.pack(pady=5)
        id_entry = Entry(login_win)
        id_entry.pack()

        def on_role_change(*args):
            if role_var.get() == "sinh viên":
                id_label.config(text="Mã số sinh viên:")
            else:
                id_label.config(text="Mã giảng viên:")

        role_var.trace("w", on_role_change)

        def login():
            name = name_entry.get().strip()
            role = role_var.get()
            id_value = id_entry.get().strip()
            if not name or not id_value:
                messagebox.showerror("Lỗi", "Vui lòng nhập đầy đủ thông tin!")
                return
            conn = sqlite3.connect(HISTORY_DB)
            c = conn.cursor()
            if role == "sinh viên":
                c.execute("SELECT name FROM users WHERE name = ? AND role = ? AND student_id = ? AND password = ?", (name, role, id_value, id_value))
            else:
                c.execute("SELECT name FROM users WHERE name = ? AND role = ? AND lecturer_id = ? AND password = ?", (name, role, id_value, id_value))
            user = c.fetchone()
            conn.close()
            if user:
                self.logged_in_user = id_value
                self.user_role = role
                messagebox.showinfo("Thành công", f"Đăng nhập thành công! Chào {user[0]}")
                login_win.destroy()
                self.login_win.destroy()
            else:
                messagebox.showerror("Lỗi", "Sai thông tin đăng nhập!")

        Button(login_win, text="Đăng nhập", command=login).pack(pady=10)

    # ================================
    # THU THẬP FACE
    # ================================
    def open_collect_data(self):
        face_script = BASE_DIR / "modelface" / "face.py"
        if not face_script.exists():
            messagebox.showerror("Lỗi", f"Không tìm thấy file: {face_script}")
            return

        try:
            subprocess.Popen(["python", str(face_script)])
            messagebox.showinfo("OK", "Đang chạy chương trình thu thập khuôn mặt.")
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    # ================================
    # CAMERA QUIZ
    # ================================
    def start_camera_inside_quiz(self):

        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.read(str(MODEL_PATH))

        with open(MODEL_DIR / "label_map.json", "r", encoding="utf-8") as f:
            self.label_map = {int(k): v for k, v in json.load(f).items()}

        self.cam = cv2.VideoCapture(0)
        detector = cv2.CascadeClassifier(str(BASE_DIR / "modelface" / "haarcascade_frontalface_default.xml"))

        self.user_confirmed = None

        def update_frame():
            ret, frame = self.cam.read()
            if not ret:
                self.quiz_win.after(30, update_frame)
                return

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Ghim user
            if self.user_confirmed is None:
                faces = detector.detectMultiScale(gray, 1.3, 5)

                if len(faces) > 0:
                    (x, y, w, h) = faces[0]
                    face_crop = gray[y:y+h, x:x+w]

                    label, confidence = self.recognizer.predict(face_crop)

                    if confidence < 70:
                        user_name = self.label_map.get(label, None)

                        if user_name and (FACES_DIR / user_name).exists():
                            self.user_confirmed = user_name
                            self.name_label.config(text=f"Người làm bài: {self.user_confirmed}")
                    else:
                        self.name_label.config(text="Đang nhận diện...")

            # Render cam
            cam_w = self.camera_panel.winfo_width()
            cam_h = self.camera_panel.winfo_height()

            if cam_w > 10 and cam_h > 10:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb = Image.fromarray(rgb).resize((cam_w, cam_h))
                imgtk = ImageTk.PhotoImage(image=rgb)

                self.camera_panel.imgtk = imgtk
                self.camera_panel.configure(image=imgtk)

            self.quiz_win.after(30, update_frame)

        update_frame()

    # ================================
    # DANH SÁCH USER + TRAIN
    # ================================
    def open_face_list(self):
        win = Toplevel(self.master)
        win.title("Danh sách người đã quét")
        win.geometry("500x500")

        Label(win, text="Danh sách user", font=("Arial", 14)).pack(pady=10)

        lst = Listbox(win, width=40, height=15)
        lst.pack()

        def refresh():
            lst.delete(0, END)
            if FACES_DIR.exists():
                for name in os.listdir(FACES_DIR):
                    if (FACES_DIR / name).is_dir():
                        lst.insert(END, name)

        refresh()

        def delete_user():
            sel = lst.curselection()
            if not sel:
                messagebox.showwarning("Lỗi", "Bạn phải chọn user.")
                return

            name = lst.get(sel[0])
            import shutil
            shutil.rmtree(FACES_DIR / name, ignore_errors=True)

            messagebox.showinfo("OK", "Đã xóa.")
            refresh()

        Button(win, text="Xóa user", command=delete_user).pack(pady=10)

        # TRAIN MODEL
        def train_model():
            faces, labels = [], []
            label_map = {}
            class_id = 0

            if not FACES_DIR.exists():
                messagebox.showerror("Lỗi", "Không tìm thấy thư mục dữ liệu face")
                return

            for name in os.listdir(FACES_DIR):
                user_dir = FACES_DIR / name
                if not user_dir.is_dir():
                    continue

                label_map[class_id] = name

                for img_name in os.listdir(user_dir):
                    img = cv2.imread(str(user_dir / img_name), cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    faces.append(img)
                    labels.append(class_id)

                class_id += 1

            if len(faces) < 2:
                messagebox.showwarning("Lỗi", "Không đủ ảnh để train!")
                return

            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.train(faces, labels)

            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            recognizer.save(str(MODEL_PATH))

            with open(MODEL_DIR / "label_map.json", "w", encoding="utf-8") as f:
                json.dump(label_map, f, indent=2, ensure_ascii=False)

            messagebox.showinfo("OK", "Train model thành công!")

        Button(win, text="Train model", command=train_model).pack(pady=10)

    # ================================
    # IMPORT QUESTIONS FROM FILE
    # ================================
    def open_import_window(self):
        # Choose source file
        path = filedialog.askopenfilename(
            title="Chọn file câu hỏi (json/csv/xlsx)",
            filetypes=[("JSON", "*.json"), ("CSV", "*.csv"), ("Excel", "*.xlsx"), ("All files", "*")]
        )
        if not path:
            return

        # Ask where to save resulting DB
        dest = filedialog.asksaveasfilename(title="Lưu file DB", defaultextension=".db",
                                            filetypes=[("SQLite DB", "*.db")])
        if not dest:
            return

        try:
            questions = self._parse_questions_from_file(path)
        except Exception as e:
            messagebox.showerror("Lỗi đọc file", str(e))
            return

        if not questions:
            messagebox.showwarning("Không có câu hỏi", "Không tìm thấy câu hỏi hợp lệ trong file.")
            return

        try:
            self._create_db_from_questions(questions, dest)
        except Exception as e:
            messagebox.showerror("Lỗi lưu DB", str(e))
            return

        messagebox.showinfo("Thành công", f"Đã tạo DB: {dest} ({len(questions)} câu)")

    def open_question_form(self):
        self.open_question_management()

    # ================================
    # CHỌN BỘ ĐỀ THI ĐỂ LÀM QUIZ
    # ================================
    def open_quiz_selection(self):
        exams_dir = BASE_DIR / "exams"
        if not exams_dir.exists():
            messagebox.showerror("Lỗi", "Không có bộ đề thi nào!")
            return

        exam_folders = [f for f in exams_dir.iterdir() if f.is_dir() and (f / "questions.db").exists()]
        if not exam_folders:
            messagebox.showerror("Lỗi", "Không có bộ đề thi nào có câu hỏi!")
            return

        win = Toplevel(self.master)
        win.title("Chọn bộ đề thi")
        win.geometry("400x300")

        Label(win, text="Chọn bộ đề thi để làm quiz:", font=("Arial", 12)).pack(pady=10)

        listbox = Listbox(win, width=50, height=10)
        listbox.pack(pady=10)

        for folder in exam_folders:
            listbox.insert(END, folder.name)

        def select_quiz():
            sel = listbox.curselection()
            if not sel:
                messagebox.showwarning("Lỗi", "Hãy chọn một bộ đề thi!")
                return
            selected_name = listbox.get(sel[0])
            db_path = exams_dir / selected_name / "questions.db"
            win.destroy()
            
            # Hỏi thời gian làm bài
            time_limit = simpledialog.askinteger("Thời gian làm bài", "Nhập thời gian làm bài (phút), (nhập \"0\" để không thiết lập giới hạn thời gian làm bài):", minvalue=0)
            if time_limit is None:
                return  # Hủy
            self.open_quiz_window(str(db_path), time_limit)

        Button(win, text="Chọn", command=select_quiz, width=20).pack(pady=10)

    # ================================
    # QUẢN LÝ CÂU HỎI THỦ CÔNG
    # ================================
    def open_question_management(self):
        if not self.select_exam_folder():
            return
        self.init_question_db()
        self.open_question_input_window()

    def select_exam_folder(self):
        # Tạo thư mục exams nếu chưa có
        exams_dir = BASE_DIR / "exams"
        exams_dir.mkdir(exist_ok=True)
        
        # Dialog chọn lựa
        choice_win = Toplevel(self.master)
        choice_win.title("Chọn bộ đề thi")
        choice_win.geometry("300x150")
        choice_win.resizable(False, False)
        
        Label(choice_win, text="Bạn muốn:", font=("Arial", 12)).pack(pady=10)
        
        def choose_existing():
            choice_win.destroy()
            folder = filedialog.askdirectory(title="Chọn bộ đề thi đã có", initialdir=str(exams_dir))
            if folder:
                self.selected_folder = Path(folder)
                self.DB_PATH = self.selected_folder / "questions.db"
                return True
            return False
        
        def create_new():
            choice_win.destroy()
            name = simpledialog.askstring("Tạo bộ đề thi mới", "Nhập tên bộ đề thi:")
            if name:
                self.selected_folder = exams_dir / name.strip()
                self.selected_folder.mkdir(exist_ok=True)
                self.DB_PATH = self.selected_folder / "questions.db"
                return True
            return False
        
        def delete_exam_folder():
            folder = filedialog.askdirectory(title="Chọn bộ đề thi để xóa", initialdir=str(exams_dir))
            if not folder:
                return
            confirm = messagebox.askyesno("Xác nhận", f"Bạn có chắc muốn xóa toàn bộ bộ đề thi '{Path(folder).name}'? Hành động này không thể hoàn tác!")
            if not confirm:
                return
            import shutil
            try:
                shutil.rmtree(folder)
                messagebox.showinfo("Thành công", f"Đã xóa bộ đề thi '{Path(folder).name}'!")
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể xóa: {str(e)}")
        
        Button(choice_win, text="Chọn bộ đề thi đã có", command=lambda: choose_existing(), width=20).pack(pady=5)
        Button(choice_win, text="Tạo bộ đề thi mới", command=lambda: create_new(), width=20).pack(pady=5)
        Button(choice_win, text="Xóa bộ đề thi", command=delete_exam_folder, width=20).pack(pady=5)
        
        self.master.wait_window(choice_win)
        
        if self.DB_PATH is None:
            return False
        return True

    def init_question_db(self):
        if self.DB_PATH is None:
            return
        conn = sqlite3.connect(self.DB_PATH)
        c = conn.cursor()
        c.execute('''
            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                option_a TEXT NOT NULL,
                option_b TEXT NOT NULL,
                option_c TEXT NOT NULL,
                option_d TEXT NOT NULL,
                correct TEXT NOT NULL
            )
        ''')
        conn.commit()
        conn.close()

    def open_question_input_window(self):
        win = Toplevel(self.master)
        win.title("Tạo câu hỏi trắc nghiệm")
        win.geometry("500x600")

        # Nhập câu hỏi
        Label(win, text="Nhập câu hỏi:").pack(pady=5)
        entry_question = Text(win, height=4, width=50)
        entry_question.pack()

        # Các đáp án
        Label(win, text="Đáp án A:").pack(pady=2)
        entry_a = Entry(win, width=50)
        entry_a.pack()

        Label(win, text="Đáp án B:").pack(pady=2)
        entry_b = Entry(win, width=50)
        entry_b.pack()

        Label(win, text="Đáp án C:").pack(pady=2)
        entry_c = Entry(win, width=50)
        entry_c.pack()

        Label(win, text="Đáp án D:").pack(pady=2)
        entry_d = Entry(win, width=50)
        entry_d.pack()

        # Đáp án đúng
        Label(win, text="Đáp án đúng (A/B/C/D):").pack(pady=5)
        entry_correct = Entry(win, width=10)
        entry_correct.pack()

        # Nhập ID để xóa
        Label(win, text="ID câu hỏi cần xóa:").pack(pady=5)
        entry_id = Entry(win, width=10)
        entry_id.pack()

        def save_question():
            q = entry_question.get("1.0", END).strip()
            a = entry_a.get().strip()
            b = entry_b.get().strip()
            c_op = entry_c.get().strip()
            d = entry_d.get().strip()
            correct = entry_correct.get().strip()

            if not all([q, a, b, c_op, d, correct]):
                messagebox.showerror("Lỗi", "Không được bỏ trống trường nào!")
                return

            conn = sqlite3.connect(self.DB_PATH)
            c = conn.cursor()
            c.execute(
                "INSERT INTO questions (question, option_a, option_b, option_c, option_d, correct) VALUES (?, ?, ?, ?, ?, ?)",
                (q, a, b, c_op, d, correct)
            )
            conn.commit()
            conn.close()

            messagebox.showinfo("Thành công", "Câu hỏi đã được lưu!")

            entry_question.delete("1.0", END)
            entry_a.delete(0, END)
            entry_b.delete(0, END)
            entry_c.delete(0, END)
            entry_d.delete(0, END)
            entry_correct.delete(0, END)

        def delete_question():
            q_id = entry_id.get().strip()
            if not q_id:
                messagebox.showerror("Lỗi", "Nhập ID câu hỏi cần xóa!")
                return

            try:
                q_id = int(q_id)
            except ValueError:
                messagebox.showerror("Lỗi", "ID phải là số!")
                return

            conn = sqlite3.connect(self.DB_PATH)
            c = conn.cursor()
            c.execute("SELECT * FROM questions WHERE id = ?", (q_id,))
            if not c.fetchone():
                messagebox.showerror("Lỗi", "Không tìm thấy câu hỏi với ID này!")
                conn.close()
                return

            c.execute("DELETE FROM questions WHERE id = ?", (q_id,))
            conn.commit()
            conn.close()

            self.renumber_question_ids()

            messagebox.showinfo("Thành công", "Câu hỏi đã được xóa!")
            entry_id.delete(0, END)

        def show_questions():
            conn = sqlite3.connect(self.DB_PATH)
            c = conn.cursor()
            c.execute("SELECT id, question FROM questions")
            rows = c.fetchall()
            conn.close()

            if not rows:
                messagebox.showinfo("Danh sách", "Không có câu hỏi nào.")
                return

            list_win = Toplevel(win)
            list_win.title("Danh sách câu hỏi")
            list_win.geometry("600x400")

            scrollbar = Scrollbar(list_win)
            scrollbar.pack(side=RIGHT, fill=Y)

            listbox = Listbox(list_win, yscrollcommand=scrollbar.set, width=80, height=20)
            for row in rows:
                listbox.insert(END, f"ID: {row[0]} - {row[1][:50]}...")
            listbox.pack(side=LEFT, fill=BOTH)

            scrollbar.config(command=listbox.yview)

        def delete_all_questions():
            confirm = messagebox.askyesno("Xác nhận", "Bạn có chắc muốn xóa toàn bộ đề thi này? Hành động này không thể hoàn tác!")
            if not confirm:
                return

            conn = sqlite3.connect(self.DB_PATH)
            c = conn.cursor()
            c.execute("DROP TABLE IF EXISTS questions")
            # Recreate empty table
            c.execute('''
                CREATE TABLE questions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    option_a TEXT NOT NULL,
                    option_b TEXT NOT NULL,
                    option_c TEXT NOT NULL,
                    option_d TEXT NOT NULL,
                    correct TEXT NOT NULL
                )
            ''')
            conn.commit()
            conn.close()

            messagebox.showinfo("Thành công", "Đã xóa toàn bộ câu hỏi trong bộ đề thi này!")

            # Clear fields
            entry_question.delete("1.0", END)
            entry_a.delete(0, END)
            entry_b.delete(0, END)
            entry_c.delete(0, END)
            entry_d.delete(0, END)
            entry_correct.delete(0, END)
            entry_id.delete(0, END)

        # Nút lưu
        Button(win, text="Lưu câu hỏi", command=save_question, bg="#4CAF50", fg="white", width=20).pack(pady=5)

        # Nút xóa
        Button(win, text="Xóa câu hỏi", command=delete_question, bg="#f44336", fg="white", width=20).pack(pady=5)

        # Nút hiển thị danh sách
        Button(win, text="Hiển thị danh sách câu hỏi", command=show_questions, bg="#2196F3", fg="white", width=25).pack(pady=5)

        # Nút xóa toàn bộ
        Button(win, text="Xóa toàn bộ đề thi", command=delete_all_questions, bg="#FF5722", fg="white", width=25).pack(pady=10)

    def renumber_question_ids(self):
        if self.DB_PATH is None:
            return
        
        conn = sqlite3.connect(self.DB_PATH)
        c = conn.cursor()
        
        # Tạo bảng tạm với dữ liệu
        c.execute("CREATE TABLE temp_questions AS SELECT * FROM questions ORDER BY id")
        
        # Xóa bảng cũ
        c.execute("DROP TABLE questions")
        
        # Tạo lại bảng với ID mới
        c.execute('''
            CREATE TABLE questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                option_a TEXT NOT NULL,
                option_b TEXT NOT NULL,
                option_c TEXT NOT NULL,
                option_d TEXT NOT NULL,
                correct TEXT NOT NULL
            )
        ''')
        
        # Chèn lại dữ liệu từ bảng tạm, ID sẽ tự động tăng từ 1
        c.execute("INSERT INTO questions (question, option_a, option_b, option_c, option_d, correct) SELECT question, option_a, option_b, option_c, option_d, correct FROM temp_questions")
        
        # Xóa bảng tạm
        c.execute("DROP TABLE temp_questions")
        
        conn.commit()
        conn.close()

    def _parse_questions_from_file(self, path):
        ext = Path(path).suffix.lower()

        def normalize_row(d):
            # Ensure keys exist and return dict with expected fields
            q = d.get("question") or d.get("Question") or d.get("question_text")
            a = d.get("option_a") or d.get("a") or d.get("A")
            b = d.get("option_b") or d.get("b") or d.get("B")
            c = d.get("option_c") or d.get("c") or d.get("C")
            dopt = d.get("option_d") or d.get("d") or d.get("D")
            correct = d.get("correct") or d.get("answer") or d.get("Correct")
            return {
                "question": str(q).strip() if q is not None else "",
                "option_a": str(a).strip() if a is not None else "",
                "option_b": str(b).strip() if b is not None else "",
                "option_c": str(c).strip() if c is not None else "",
                "option_d": str(dopt).strip() if dopt is not None else "",
                "correct": str(correct).strip().upper() if correct is not None else ""
            }

        rows = []

        if ext == ".json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    # maybe questions under key
                    # try common keys
                    for key in ("questions", "data", "items"):
                        if key in data and isinstance(data[key], list):
                            data = data[key]
                            break
                if not isinstance(data, list):
                    raise ValueError("JSON phải chứa một mảng các câu hỏi")
                for item in data:
                    if isinstance(item, dict):
                        rows.append(normalize_row(item))

        elif ext == ".csv":
            with open(path, newline="", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                for item in reader:
                    rows.append(normalize_row(item))

        elif ext == ".xlsx":
            try:
                from openpyxl import load_workbook
            except Exception:
                raise RuntimeError("openpyxl chưa được cài đặt. Cài bằng 'pip install openpyxl' để hỗ trợ .xlsx")

            wb = load_workbook(path, read_only=True)
            sheet = wb[wb.sheetnames[0]]
            header = []
            for i, row in enumerate(sheet.iter_rows(values_only=True)):
                if i == 0:
                    header = [str(x).strip() if x is not None else "" for x in row]
                    continue
                item = {header[j]: row[j] for j in range(len(header)) if header[j]}
                rows.append(normalize_row(item))

        else:
            raise ValueError("Định dạng file không được hỗ trợ. Vui lòng dùng json/csv/xlsx")

        # filter out invalid rows
        filtered = [r for r in rows if r["question"]]
        return filtered

    def _create_db_from_questions(self, questions, dest_db_path):
        conn = sqlite3.connect(dest_db_path)
        c = conn.cursor()
        c.execute("DROP TABLE IF EXISTS questions")
        c.execute("""
            CREATE TABLE questions(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT,
                option_a TEXT,
                option_b TEXT,
                option_c TEXT,
                option_d TEXT,
                correct TEXT
            )
        """)

        for q in questions:
            c.execute(
                "INSERT INTO questions(question, option_a, option_b, option_c, option_d, correct) VALUES (?, ?, ?, ?, ?, ?)",
                (q["question"], q["option_a"], q["option_b"], q["option_c"], q["option_d"], q["correct"])
            )

        conn.commit()
        conn.close()

    # ================================
    # MỞ QUIZ
    # ================================
    def open_quiz_window(self, db_path, time_limit=None):

        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT * FROM questions")
        rows = cur.fetchall()
        cols = [desc[0] for desc in cur.description]
        conn.close()

        self.question_data = rows
        self.cols = cols

        if "correct" not in cols:
            messagebox.showerror("Lỗi", "Database thiếu cột 'correct'")
            return

        self.answer_col_index = cols.index("correct")

        self.current_q = 0
        self.correct_count = 0
        self.start_time = datetime.now()

        self.quiz_win = Toplevel(self.master)
        self.quiz_win.title("Làm bài trắc nghiệm")
        self.quiz_win.geometry("900x600")

        # Timer
        self.time_limit = time_limit
        self.remaining_time = time_limit * 60 if time_limit else None
        self.timer_label = None
        if self.remaining_time:
            self.timer_label = Label(self.quiz_win, text="", font=("Arial", 14), fg="red")
            self.timer_label.place(relx=0.8, rely=0.05)
            self.update_timer()

        self.question_label = Label(self.quiz_win, text="", font=("Arial", 14), wraplength=850)
        self.question_label.pack(pady=20)

        self.answer_var = StringVar()
        self.radio_buttons = []

        for i in range(4):
            rb = Radiobutton(self.quiz_win, text="", variable=self.answer_var,
                             value=str(i), font=("Arial", 12), anchor="w")
            rb.pack(fill="x", padx=60)
            self.radio_buttons.append(rb)

        self.prev_btn = Button(self.quiz_win, text="Trước", command=self.prev_question, width=12)
        self.next_btn = Button(self.quiz_win, text="Tiếp theo", command=self.next_question, width=12)
        self.submit_btn = Button(self.quiz_win, text="Nộp bài", command=self.submit_quiz, width=12)

        self.prev_btn.pack(pady=5)
        self.next_btn.pack(pady=5)
        self.submit_btn.pack()

        # Hiển thị user đã đăng nhập
        Label(self.quiz_win, text=f"Người làm bài: {self.logged_in_user}", font=("Arial", 12)).place(relx=0.60, rely=0.45)

        self.load_question()

    # ================================
    # PREV CÂU
    # ================================
    def prev_question(self):
        if self.current_q > 0:
            self.current_q -= 1
            self.load_question()
    def load_question(self):
        row = self.question_data[self.current_q]

        q_index = self.cols.index("question")
        q_text = row[q_index]

        self.question_label.config(text=f"Câu {self.current_q + 1}: {q_text}")

        opts = [
            row[self.cols.index("option_a")],
            row[self.cols.index("option_b")],
            row[self.cols.index("option_c")],
            row[self.cols.index("option_d")],
        ]

        for i, rb in enumerate(self.radio_buttons):
            rb.config(text=opts[i])

        self.answer_var.set("")

        # Update button states
        self.prev_btn.config(state=NORMAL if self.current_q > 0 else DISABLED)
        self.next_btn.config(state=NORMAL if self.current_q < len(self.question_data) - 1 else DISABLED)

    # ================================
    # NEXT CÂU
    # ================================
    def next_question(self):
        if self.answer_var.get() == "":
            messagebox.showwarning("Thiếu đáp án", "Hãy chọn đáp án!")
            return

        selected = int(self.answer_var.get())
        selected_letter = ["A", "B", "C", "D"][selected]

        correct_letter = str(self.question_data[self.current_q][self.answer_col_index]).upper()

        if selected_letter == correct_letter:
            self.correct_count += 1

        if self.current_q < len(self.question_data) - 1:
            self.current_q += 1
            self.load_question()
        else:
            messagebox.showinfo("Thông báo", "Đã hoàn thành tất cả câu hỏi. Nhấn 'Nộp bài' để xem kết quả.")

    # ================================
    # NỘP BÀI
    # ================================
    def submit_quiz(self):
        if self.answer_var.get() != "":
            selected = int(self.answer_var.get())
            selected_letter = ["A", "B", "C", "D"][selected]
            correct_letter = str(self.question_data[self.current_q][self.answer_col_index]).upper()

            if selected_letter == correct_letter:
                self.correct_count += 1

        self.show_result()

    def update_timer(self):
        if self.remaining_time is None or self.remaining_time <= 0:
            if self.remaining_time == 0:
                messagebox.showinfo("Hết thời gian", "Thời gian làm bài đã hết. Bài sẽ được nộp tự động.")
                self.submit_quiz()
            return

        minutes = self.remaining_time // 60
        seconds = self.remaining_time % 60
        self.timer_label.config(text=f"Thời gian: {minutes:02d}:{seconds:02d}")
        self.remaining_time -= 1
        self.quiz_win.after(1000, self.update_timer)

    # ================================
    # KẾT QUẢ + LƯU LỊCH SỬ
    # ================================
    def show_result(self):
        total = len(self.question_data)
        correct = self.correct_count

        # Tính thời gian hoàn thành
        end_time = datetime.now()
        duration = end_time - self.start_time
        duration_str = f"{duration.seconds // 3600:02d}:{(duration.seconds % 3600) // 60:02d}:{duration.seconds % 60:02d}"

        username = self.logged_in_user
        conn = sqlite3.connect(HISTORY_DB)
        c = conn.cursor()
        # Use local time so the history shows the exact local timestamp
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        c.execute("INSERT INTO history(username, total, correct, wrong, timestamp, duration) VALUES (?, ?, ?, ?, ?, ?)",
              (username, total, correct, total - correct, ts, duration_str))
        conn.commit()
        conn.close()

        messagebox.showinfo("Hoàn thành!",
                            f"Tổng câu: {total}\n"
                            f"Đúng: {correct}\n"
                            f"Sai: {total - correct}")

        if self.cam:
            self.cam.release()

        cv2.destroyAllWindows()
        self.quiz_win.destroy()

    # ================================
    # LỊCH SỬ (CÓ XÓA TỪNG DÒNG)
    # ================================
    def open_history_window(self):
        if self.logged_in_user is None:
            messagebox.showerror("Lỗi", "Vui lòng đăng nhập trước!")
            return

        win = Toplevel(self.master)
        win.title("Lịch sử bài đã làm")
        win.geometry("750x450")

        cols = ("id", "username", "total", "correct", "wrong", "datetime", "duration")
        tree = ttk.Treeview(win, columns=cols, show="headings")

        tree.heading("id", text="ID")
        tree.heading("username", text="Người làm bài")
        tree.heading("total", text="Tổng")
        tree.heading("correct", text="Đúng")
        tree.heading("wrong", text="Sai")
        tree.heading("datetime", text="Thời gian hoàn thành")
        tree.heading("duration", text="Tổng thời gian")

        tree.column("id", width=40)
        tree.column("username", width=150)
        tree.column("total", width=60)
        tree.column("correct", width=60)
        tree.column("wrong", width=60)
        tree.column("datetime", width=150)
        tree.column("duration", width=100)

        tree.pack(fill=BOTH, expand=True, pady=10)

        # LOAD
        def load_history():
            for i in tree.get_children():
                tree.delete(i)

            conn = sqlite3.connect(HISTORY_DB)
            c = conn.cursor()
            c.execute("SELECT id, username, total, correct, wrong, timestamp, duration FROM history ORDER BY id ASC")
            rows = c.fetchall()
            conn.close()

            for r in rows:
                tree.insert("", END, values=r)

        load_history()

        # XÓA DÒNG
        def delete_selected():
            sel = tree.selection()
            if not sel:
                messagebox.showwarning("Cảnh báo", "Bạn phải chọn một dòng để xóa!")
                return

            item = tree.item(sel[0])
            row_id = item["values"][0]

            confirm = messagebox.askyesno("Xác nhận", f"Bạn có chắc muốn xóa ID {row_id}?")
            if not confirm:
                return

            conn = sqlite3.connect(HISTORY_DB)
            c = conn.cursor()

            # Xóa dòng được chọn
            c.execute("DELETE FROM history WHERE id = ?", (row_id,))
            conn.commit()

            # Lấy lại dữ liệu còn lại
            c.execute("SELECT username, total, correct, wrong, timestamp, duration FROM history ORDER BY id ASC")
            remaining = c.fetchall()

            # Xóa bảng cũ
            c.execute("DROP TABLE IF EXISTS history")

            # Tạo lại bảng mới với ID AUTO_INCREMENT (giữ DEFAULT CURRENT_TIMESTAMP)
            c.execute("""
                CREATE TABLE history(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT,
                    total INTEGER,
                    correct INTEGER,
                    wrong INTEGER,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    duration TEXT
                )
            """)

            # Chèn lại dữ liệu với thứ tự ID mới
            for row in remaining:
                c.execute(
                    "INSERT INTO history(username, total, correct, wrong, timestamp, duration) VALUES (?, ?, ?, ?, ?, ?)",
                    row
                )

            conn.commit()
            conn.close()

            load_history()

            messagebox.showinfo("Thành công", "Đã xóa và sắp xếp lại ID!")


        Button(win, text="Xóa dòng đã chọn", command=delete_selected, width=20).pack(pady=5)


        Button(win, text="Xóa tài khoản", command=self.delete_account, width=20).pack(pady=5)

    # ================================
    # TIẾN BỘ HỌC TẬP
    # ================================
    def open_progress_window(self):
        if self.logged_in_user is None:
            messagebox.showerror("Lỗi", "Vui lòng đăng nhập trước!")
            return

        win = Toplevel(self.master)
        win.title("Tiến bộ học tập")
        win.geometry("1000x700")

        # Lấy dữ liệu lịch sử
        conn = sqlite3.connect(HISTORY_DB)
        c = conn.cursor()
        c.execute("SELECT total, correct, wrong, timestamp, duration FROM history WHERE username = ? ORDER BY timestamp ASC", (self.logged_in_user,))
        rows = c.fetchall()
        conn.close()

        if not rows:
            messagebox.showinfo("Thông tin", "Bạn chưa làm bài nào để theo dõi tiến bộ.")
            win.destroy()
            return

        # Tính toán thống kê
        total_quizzes = len(rows)
        total_questions = sum(r[0] for r in rows)
        total_correct = sum(r[1] for r in rows)
        total_wrong = sum(r[2] for r in rows)
        avg_score = (total_correct / total_questions) * 100 if total_questions > 0 else 0

        # Thời gian trung bình (giả sử duration là HH:MM:SS)
        durations = []
        for r in rows:
            if r[4]:
                try:
                    h, m, s = map(int, r[4].split(':'))
                    durations.append(h * 3600 + m * 60 + s)
                except:
                    pass
        avg_duration = sum(durations) / len(durations) if durations else 0
        avg_duration_str = f"{int(avg_duration // 3600):02d}:{int((avg_duration % 3600) // 60):02d}:{int(avg_duration % 60):02d}"

        # Hiển thị thống kê
        stats_frame = Frame(win)
        stats_frame.pack(pady=10)

        Label(stats_frame, text=f"Tổng số bài làm: {total_quizzes}", font=("Arial", 12)).grid(row=0, column=0, sticky=W, padx=10)
        Label(stats_frame, text=f"Tổng câu hỏi: {total_questions}", font=("Arial", 12)).grid(row=1, column=0, sticky=W, padx=10)
        Label(stats_frame, text=f"Điểm trung bình: {avg_score:.2f}%", font=("Arial", 12)).grid(row=2, column=0, sticky=W, padx=10)
        Label(stats_frame, text=f"Thời gian trung bình: {avg_duration_str}", font=("Arial", 12)).grid(row=3, column=0, sticky=W, padx=10)

        # Biểu đồ
        fig, ax = plt.subplots(figsize=(8, 4))
        timestamps = [datetime.strptime(r[3], "%Y-%m-%d %H:%M:%S") for r in rows]
        scores = [(r[1] / r[0]) * 100 for r in rows]  # % đúng

        ax.plot(timestamps, scores, marker='o', linestyle='-')
        ax.set_title("Điểm số theo thời gian")
        ax.set_xlabel("Thời gian")
        ax.set_ylabel("Điểm (%)")
        ax.grid(True)
        plt.xticks(rotation=45)

        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=BOTH, expand=True)

    # ================================
    # XÓA TÀI KHOẢN
    # ================================
    def delete_account(self):
        confirm = messagebox.askyesno("Xác nhận", f"Bạn có chắc muốn xóa tài khoản {self.logged_in_user}? Tất cả dữ liệu sẽ bị mất!")
        if not confirm:
            return

        # Xóa user
        conn = sqlite3.connect(HISTORY_DB)
        c = conn.cursor()
        if self.user_role == "sinh viên":
            c.execute("DELETE FROM users WHERE student_id = ?", (self.logged_in_user,))
        else:
            c.execute("DELETE FROM users WHERE lecturer_id = ?", (self.logged_in_user,))
        # Xóa lịch sử của user
        c.execute("DELETE FROM history WHERE username = ?", (self.logged_in_user,))
        conn.commit()
        conn.close()

        messagebox.showinfo("Thành công", "Tài khoản đã được xóa. Ứng dụng sẽ thoát.")
        self.master.destroy()

    # ================================
    # ĐĂNG XUẤT TÀI KHOẢN
    # ================================
    def logout_account(self):
        confirm = messagebox.askyesno("Xác nhận", "Bạn có chắc muốn đăng xuất?")
        if not confirm:
            return

        # Reset trạng thái
        self.logged_in_user = None
        self.user_role = None

        # Ẩn giao diện chính
        self.master.withdraw()

        # Tạo lại cửa sổ đăng nhập
        self.create_login_window()

        # Chờ đăng nhập lại
        self.master.wait_window(self.login_win)

        if self.logged_in_user is None:
            self.master.destroy()
            return

        # Nếu đăng nhập thành công, hiển thị lại giao diện chính
        self.master.deiconify()
        # Xóa các widget cũ và tạo lại
        for widget in self.master.winfo_children():
            widget.destroy()
        self.create_main_interface()


# ================================
# RUN APP
# ================================
if __name__ == "__main__":
    root = Tk()
    app = QuizApp(root)
    root.mainloop()

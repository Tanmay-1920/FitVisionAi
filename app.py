from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import customtkinter as ctk
from PIL import Image, ImageTk
from tkinter import messagebox

from database import (
    initialize_database,
    get_summary,
    get_workouts
)

from workout_engine import WorkoutEngine


# =====================================================
# CONFIGURATION
# =====================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")

BG = "#0B1120"
SIDEBAR = "#111C2D"
PANEL = "#182538"
PANEL_LIGHT = "#26364B"

ACCENT = "#4ADE80"
ACCENT_HOVER = "#22C55E"

WHITE = "#F1F5F9"
MUTED = "#94A3B8"

RED_DARK = "#991B1B"


# =====================================================
# MAIN APPLICATION
# =====================================================

class FitVisionApp(ctk.CTk):

    def __init__(self):

        super().__init__()

        initialize_database()

        self.engine = WorkoutEngine()

        self.camera_job = None
        self.camera_image = None
        self.camera_photo = None
        self.title("FitVision AI")

        self.geometry("1280x820")
        self.minsize(1050, 700)

        self.configure(fg_color=BG)

        self.protocol(
            "WM_DELETE_WINDOW",
            self.close_app
        )

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.create_sidebar()

        self.content = ctk.CTkFrame(
            self,
            fg_color=BG,
            corner_radius=0
        )

        self.content.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=22,
            pady=15
        )

        self.show_overview()


    # =================================================
    # SIDEBAR
    # =================================================

    def create_sidebar(self):

        self.sidebar = ctk.CTkFrame(
            self,
            width=215,
            corner_radius=0,
            fg_color=SIDEBAR
        )

        self.sidebar.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        self.sidebar.grid_propagate(False)

        ctk.CTkLabel(
            self.sidebar,
            text="FitVision AI",
            font=("Segoe UI", 27, "bold"),
            text_color=ACCENT
        ).pack(pady=(35, 5))

        ctk.CTkLabel(
            self.sidebar,
            text="INTELLIGENT FITNESS",
            font=("Segoe UI", 11),
            text_color=MUTED
        ).pack(pady=(0, 35))

        self.nav_buttons = {}

        pages = [
            ("Overview", self.show_overview),
            ("Live Workout", self.show_live),
            ("Workout History", self.show_history),
            ("Analytics", self.show_analytics),
            ("AI Model", self.show_model)
        ]

        for name, command in pages:

            button = ctk.CTkButton(
                self.sidebar,
                text=name,
                command=command,
                height=45,
                anchor="w",
                corner_radius=8,
                fg_color="transparent",
                hover_color=PANEL_LIGHT,
                text_color=WHITE,
                font=("Segoe UI", 14)
            )

            button.pack(
                fill="x",
                padx=13,
                pady=5
            )

            self.nav_buttons[name] = button

        bottom = ctk.CTkFrame(
            self.sidebar,
            fg_color="transparent"
        )

        bottom.pack(
            side="bottom",
            fill="x",
            padx=15,
            pady=25
        )

        ctk.CTkLabel(
            bottom,
            text="● AI ENGINE READY",
            text_color=ACCENT,
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w")

        ctk.CTkLabel(
            bottom,
            text="Local database storage",
            text_color=MUTED,
            font=("Segoe UI", 10)
        ).pack(anchor="w", pady=5)


    def highlight_navigation(self, active):

        for name, button in self.nav_buttons.items():

            if name == active:

                button.configure(
                    fg_color="#243B36",
                    text_color=ACCENT
                )

            else:

                button.configure(
                    fg_color="transparent",
                    text_color=WHITE
                )


    # =================================================
    # GENERAL HELPERS
    # =================================================

    def clear_page(self):

    # Stop camera only if it is actually running
        if self.engine.running:
            self.stop_camera(silent=True)

        # Cancel any pending camera update
        if self.camera_job is not None:

            self.after_cancel(self.camera_job)
            self.camera_job = None

        # Clear previous page
        for widget in self.content.winfo_children():
            widget.destroy()


    def page_title(self, title, subtitle):

        ctk.CTkLabel(
            self.content,
            text=title,
            font=("Segoe UI", 30, "bold"),
            text_color=WHITE
        ).pack(anchor="w")

        ctk.CTkLabel(
            self.content,
            text=subtitle,
            font=("Segoe UI", 14),
            text_color=MUTED
        ).pack(
            anchor="w",
            pady=(4, 15)
        )


    def create_card(self, parent):

        return ctk.CTkFrame(
            parent,
            fg_color=PANEL,
            corner_radius=13
        )


    def stat_card(self, parent, title, value):

        card = self.create_card(parent)

        ctk.CTkLabel(
            card,
            text=title,
            text_color=MUTED,
            font=("Segoe UI", 13)
        ).pack(
            anchor="w",
            padx=18,
            pady=(15, 5)
        )

        ctk.CTkLabel(
            card,
            text=str(value),
            text_color=ACCENT,
            font=("Segoe UI", 27, "bold")
        ).pack(
            anchor="w",
            padx=18,
            pady=(0, 15)
        )

        return card


    # =================================================
    # OVERVIEW
    # =================================================

    def show_overview(self):

        self.clear_page()

        self.highlight_navigation("Overview")

        self.page_title(
            "Workout Overview",
            "Your fitness journey, powered by AI."
        )

        summary = get_summary()

        total_reps = (
            summary["total_curls"]
            + summary["total_squats"]
            + summary["total_presses"]
        )

        minutes, seconds = divmod(
            summary["total_duration"], 60
        )

        cards = ctk.CTkFrame(
            self.content,
            fg_color="transparent"
        )

        cards.pack(fill="x")

        cards.grid_columnconfigure(
            (0, 1), weight=1
        )

        stats = [
            ("Total Workouts", summary["total_workouts"]),
            ("Tracked Movements", total_reps),
            ("Workout Time", f"{minutes}m {seconds}s"),
            ("ML Validation Accuracy", "84.89%")
        ]

        for i, (title, value) in enumerate(stats):

            card = self.stat_card(
                cards, title, value
            )

            card.grid(
                row=i // 2,
                column=i % 2,
                sticky="ew",
                padx=6,
                pady=6
            )

        breakdown = self.create_card(
            self.content
        )

        breakdown.pack(
            fill="x",
            pady=15
        )

        ctk.CTkLabel(
            breakdown,
            text="Exercise Breakdown",
            font=("Segoe UI", 20, "bold"),
            text_color=WHITE
        ).pack(
            anchor="w",
            padx=20,
            pady=(18, 15)
        )

        exercises = [
            ("Bicep Curl Arm Reps", summary["total_curls"]),
            ("Squats", summary["total_squats"]),
            ("Shoulder Press Arm Reps", summary["total_presses"])
        ]

        for name, count in exercises:

            row = ctk.CTkFrame(
                breakdown,
                fg_color="transparent"
            )

            row.pack(
                fill="x",
                padx=20,
                pady=7
            )

            ctk.CTkLabel(
                row,
                text=f"{name}: {count}",
                text_color=WHITE,
                font=("Segoe UI", 13)
            ).pack(anchor="w")

            bar = ctk.CTkProgressBar(
                row,
                progress_color=ACCENT,
                height=9
            )

            bar.pack(
                fill="x",
                pady=(7, 3)
            )

            bar.set(
                count / max(total_reps, 1)
            )

        ctk.CTkButton(
            self.content,
            text="▶   Start Workout",
            command=self.show_live,
            height=48,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            text_color=BG,
            font=("Segoe UI", 15, "bold")
        ).pack(
            fill="x",
            pady=5
        )


    # =================================================
    # LIVE WORKOUT PAGE
    # =================================================

    def show_live(self):

        self.clear_page()

        self.highlight_navigation("Live Workout")

        self.page_title(
            "Live Workout",
            "Real-time AI-powered exercise tracking."
        )

        # Exercise selector

        self.exercise_selector = ctk.CTkSegmentedButton(
            self.content,
            values=[
                "Automatic",
                "Curls",
                "Squats",
                "Press"
            ],
            command=self.change_exercise,
            height=35,
            selected_color=ACCENT,
            selected_hover_color=ACCENT_HOVER,
            unselected_color=PANEL,
            unselected_hover_color=PANEL_LIGHT
        )

        self.exercise_selector.pack(
            fill="x",
            pady=(0, 10)
        )

        selected = (
            "Automatic"
            if self.engine.mode == "AUTO"
            else {
                "CURL": "Curls",
                "SQUAT": "Squats",
                "PRESS": "Press"
            }[self.engine.manual_exercise]
        )

        self.exercise_selector.set(selected)

        # FIXED CAMERA AREA

        workout_area = ctk.CTkFrame(
            self.content,
            fg_color="transparent",
            height=420
        )

        workout_area.pack(
            fill="x",
            pady=(0, 8)
        )

        workout_area.pack_propagate(False)

        workout_area.grid_columnconfigure(
            0, weight=1
        )

        workout_area.grid_columnconfigure(
            1, weight=0, minsize=245
        )

        workout_area.grid_rowconfigure(
            0, weight=1
        )

        # Camera panel

        camera_panel = self.create_card(
            workout_area
        )

        camera_panel.configure(
            height=350
        )

        camera_panel.grid_propagate(False)
        camera_panel.pack_propagate(False)
        camera_panel.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )

        ctk.CTkLabel(
            camera_panel,
            text="LIVE CAMERA",
            font=("Segoe UI", 12, "bold"),
            text_color=MUTED
        ).pack(
            anchor="w",
            padx=14,
            pady=(10, 0)
        )

        self.camera_label = ctk.CTkLabel(
            camera_panel,
            text="CAMERA OFF\n\nClick Start Workout",
            fg_color="#080D16",
            text_color=MUTED,
            font=("Segoe UI", 18),
            corner_radius=8
        )

        self.camera_label.pack(
            fill="both",
            expand=True,
            padx=12,
            pady=10
        )

        # Statistics panel

        stats_panel = self.create_card(
            workout_area
        )

        stats_panel.configure(
            width=245,
            height=350
        )

        stats_panel.grid_propagate(False)

        stats_panel.grid(
            row=0,
            column=1,
            sticky="nsew"
        )

        ctk.CTkLabel(
            stats_panel,
            text="WORKOUT STATISTICS",
            font=("Segoe UI", 12, "bold"),
            text_color=MUTED
        ).pack(
            anchor="w",
            padx=14,
            pady=(12, 5)
        )

        self.live_labels = {}

        statistics = [
            ("exercise", "Detected Exercise"),
            ("left_reps", "Left Arm / Squat Reps"),
            ("right_reps", "Right Arm Reps"),
            ("duration", "Workout Timer"),
            ("agreement", "AI Vote Agreement")
        ]

        for key, title in statistics:

            item = ctk.CTkFrame(
                stats_panel,
                fg_color="transparent"
            )

            item.pack(
                fill="x",
                padx=14,
                pady=4
            )

            ctk.CTkLabel(
                item,
                text=title,
                font=("Segoe UI", 10),
                text_color=MUTED
            ).pack(anchor="w")

            label = ctk.CTkLabel(
                item,
                text="--",
                font=("Segoe UI", 18, "bold"),
                text_color=ACCENT
            )

            label.pack(anchor="w")

            self.live_labels[key] = label

        # Feedback

        self.feedback_label = ctk.CTkLabel(
            self.content,
            text="Ready to start your workout.",
            text_color=MUTED,
            font=("Segoe UI", 12)
        )

        self.feedback_label.pack(
            anchor="w",
            pady=(0, 7)
        )

        # Exercise totals

        totals = ctk.CTkFrame(
            self.content,
            fg_color=PANEL,
            corner_radius=12,
            height=75
        )

        totals.pack(
            fill="x",
            pady=(0, 10)
        )

        totals.pack_propagate(False)

        totals.grid_columnconfigure(
            (0, 1, 2), weight=1
        )

        self.total_labels = {}

        for i, (key, title) in enumerate([
            ("curls", "CURL ARM REPS"),
            ("squats", "SQUATS"),
            ("presses", "PRESS ARM REPS")
        ]):

            card = ctk.CTkFrame(
                totals,
                fg_color="transparent"
            )

            card.grid(
                row=0,
                column=i,
                sticky="nsew",
                padx=5
            )

            ctk.CTkLabel(
                card,
                text=title,
                font=("Segoe UI", 10),
                text_color=MUTED
            ).pack(pady=(7, 0))

            label = ctk.CTkLabel(
                card,
                text="0",
                font=("Segoe UI", 23, "bold"),
                text_color=ACCENT
            )

            label.pack()

            self.total_labels[key] = label

        # PERMANENTLY VISIBLE CONTROLS

        controls = ctk.CTkFrame(
            self.content,
            fg_color="transparent",
            height=48
        )

        controls.pack(
            fill="x",
            pady=(0, 5)
        )

        controls.pack_propagate(False)

        controls.grid_columnconfigure(
            (0, 1, 2, 3), weight=1
        )

        buttons = [
            (
                "▶ Start Workout",
                self.start_camera,
                ACCENT,
                BG
            ),
            (
                "■ Stop Workout",
                self.stop_camera,
                PANEL_LIGHT,
                WHITE
            ),
            (
                "▣ Save Workout",
                self.save_current_workout,
                "#15803D",
                WHITE
            ),
            (
                "↻ Reset",
                self.reset_workout,
                RED_DARK,
                WHITE
            )
        ]

        for i, (name, command, color, text_color) in enumerate(buttons):

            ctk.CTkButton(
                controls,
                text=name,
                command=command,
                height=42,
                corner_radius=8,
                fg_color=color,
                hover_color=PANEL_LIGHT,
                text_color=text_color,
                font=("Segoe UI", 12, "bold")
            ).grid(
                row=0,
                column=i,
                sticky="ew",
                padx=4
            )

        self.refresh_live_stats()


    # =================================================
    # CAMERA CONTROLS
    # =================================================

    def change_exercise(self, selection):

        modes = {
            "Automatic": "AUTO",
            "Curls": "CURL",
            "Squats": "SQUAT",
            "Press": "PRESS"
        }

        self.engine.set_mode(
            modes[selection]
        )

        self.refresh_live_stats()


    def start_camera(self):

        if self.engine.running:
            return

        try:

            self.engine.start()

            self.update_camera()

        except Exception as error:

            self.engine.stop()

            messagebox.showerror(
                "Camera Error",
                str(error)
            )


    
    def stop_camera(self, silent=False):

        # Cancel pending camera updates
        if self.camera_job is not None:

            self.after_cancel(
                self.camera_job
            )

            self.camera_job = None

        # Stop webcam and MediaPipe
        self.engine.stop()

        # Clear image from the Tkinter widget
        if (
            hasattr(self, "camera_label")
            and self.camera_label.winfo_exists()
        ):

            self.camera_label.configure(
                image="",
                text="CAMERA OFF\n\nClick Start Workout"
            )

        # Release Python image references
        self.camera_photo = None
        self.camera_image = None

        if (
            not silent
            and hasattr(self, "live_labels")
        ):

            self.refresh_live_stats()


    
    def update_camera(self):

        self.camera_job = None

        if not self.engine.running:
            return

        try:

            frame = self.engine.process_frame()

            if frame is None:
                raise RuntimeError(
                    "Unable to read webcam frame."
                )

            # Convert OpenCV frame to PIL image
            image = Image.fromarray(frame)

            # Get available camera preview dimensions
            width = max(
                100,
                self.camera_label.winfo_width() - 20
            )

            height = max(
                100,
                self.camera_label.winfo_height() - 20
            )

            # Limit preview size
            width = min(width, 1000)
            height = min(height, 360)

            # Preserve aspect ratio
            image.thumbnail(
                (width, height),
                Image.Resampling.LANCZOS
            )

            # Create persistent Tkinter image
            self.camera_photo = ImageTk.PhotoImage(
                image,
                master=self.camera_label
            )

            # Update camera preview
            self.camera_label.configure(
                image=self.camera_photo,
                text=""
            )

            self.refresh_live_stats()

            # Schedule next frame
            self.camera_job = self.after(
                30,
                self.update_camera
            )

        except Exception as error:

            self.stop_camera(silent=True)

            messagebox.showerror(
                "Tracking Error",
                str(error)
            )


    # =================================================
    # LIVE STATISTICS
    # =================================================

    def refresh_live_stats(self):

        if not hasattr(self, "live_labels"):
            return

        stats = self.engine.get_stats()

        minutes, seconds = divmod(
            stats["duration"], 60
        )

        values = {
            "exercise": stats["exercise"],

            "left_reps": stats["left_reps"],

            "right_reps": (
                "--"
                if stats["exercise"] == "Squats"
                else stats["right_reps"]
            ),

            "duration": (
                f"{minutes:02d}:{seconds:02d}"
            ),

            "agreement": (
                f"{stats['agreement']}%"
                if stats["mode"] == "AUTO"
                else "Manual"
            )
        }

        for key, value in values.items():

            self.live_labels[key].configure(
                text=str(value)
            )

        self.feedback_label.configure(
            text=stats["feedback"]
        )

        totals = {
            "curls": stats["curls"],
            "squats": stats["squats"],
            "presses": stats["presses"]
        }

        for key, value in totals.items():

            self.total_labels[key].configure(
                text=str(value)
            )


    # =================================================
    # WORKOUT ACTIONS
    # =================================================

    def save_current_workout(self):

        try:

            saved = self.engine.save_session()

            self.refresh_live_stats()

            if saved:

                messagebox.showinfo(
                    "Workout Saved",
                    "Your workout has been saved successfully!"
                )

            else:

                messagebox.showinfo(
                    "No Workout",
                    "Perform some repetitions before saving."
                )

        except Exception as error:

            messagebox.showerror(
                "Database Error",
                str(error)
            )


    def reset_workout(self):

        confirmed = messagebox.askyesno(
            "Reset Workout",
            "Discard the current unsaved workout?"
        )

        if confirmed:

            self.engine.reset()

            self.refresh_live_stats()


    def close_app(self):

        self.stop_camera(silent=True)

        total = sum(
            self.engine.total_reps(exercise)
            for exercise in [
                "CURL",
                "SQUAT",
                "PRESS"
            ]
        )

        if total > 0:

            answer = messagebox.askyesnocancel(
                "Unsaved Workout",
                "Would you like to save your workout before exiting?"
            )

            if answer is None:
                return

            if answer:

                try:

                    self.engine.save_session()

                except Exception as error:

                    messagebox.showerror(
                        "Database Error",
                        str(error)
                    )

                    return

        self.destroy()


    # =================================================
    # WORKOUT HISTORY
    # =================================================

    def show_history(self):

        self.clear_page()

        self.highlight_navigation("Workout History")

        self.page_title(
            "Workout History",
            "Review your previous workout sessions."
        )

        scroll = ctk.CTkScrollableFrame(
            self.content,
            fg_color="transparent"
        )

        scroll.pack(
            fill="both",
            expand=True
        )

        workouts = get_workouts()

        if not workouts:

            ctk.CTkLabel(
                scroll,
                text="No workouts saved yet.",
                text_color=MUTED
            ).pack(pady=40)

            return

        for workout in workouts:

            card = self.create_card(scroll)

            card.pack(
                fill="x",
                pady=7
            )

            date = workout["workout_date"].replace(
                "T", " "
            )

            ctk.CTkLabel(
                card,
                text=f"WORKOUT #{workout['id']:03d}",
                text_color=ACCENT,
                font=("Segoe UI", 17, "bold")
            ).pack(
                anchor="w",
                padx=20,
                pady=(15, 5)
            )

            ctk.CTkLabel(
                card,
                text=date,
                text_color=MUTED
            ).pack(
                anchor="w",
                padx=20
            )

            details = (
                f"Curl arm reps: {workout['curl_reps']}     "
                f"Squats: {workout['squat_reps']}     "
                f"Press arm reps: {workout['press_reps']}"
            )

            ctk.CTkLabel(
                card,
                text=details,
                font=("Segoe UI", 14),
                text_color=WHITE
            ).pack(
                anchor="w",
                padx=20,
                pady=10
            )

            duration = workout["duration_seconds"]

            minutes, seconds = divmod(
                duration, 60
            )

            ctk.CTkLabel(
                card,
                text=f"Duration: {minutes}m {seconds}s",
                text_color=MUTED
            ).pack(
                anchor="w",
                padx=20,
                pady=(0, 15)
            )


    # =================================================
    # ANALYTICS
    # =================================================

    
    def show_analytics(self):

        self.clear_page()

        self.highlight_navigation("Analytics")

        self.page_title(
            "Workout Analytics",
            "Track your exercise performance and progress."
        )

        summary = get_summary()
        workouts = get_workouts()

        total_reps = (
            summary["total_curls"]
            + summary["total_squats"]
            + summary["total_presses"]
        )

        minutes, seconds = divmod(
            summary["total_duration"], 60
        )

        # ---------- SUMMARY CARDS ----------

        cards = ctk.CTkFrame(
            self.content,
            fg_color="transparent"
        )

        cards.pack(fill="x")

        cards.grid_columnconfigure(
            (0, 1), weight=1
        )

        stats = [
            ("Total Workouts", summary["total_workouts"]),
            ("Total Repetitions", total_reps),
            ("Workout Duration", f"{minutes}m {seconds}s"),
            (
                "Average Repetitions",
                round(
                    total_reps /
                    max(summary["total_workouts"], 1),
                    1
                )
            )
        ]

        for i, (title, value) in enumerate(stats):

            card = self.stat_card(
                cards, title, value
            )

            card.grid(
                row=i // 2,
                column=i % 2,
                sticky="ew",
                padx=6,
                pady=6
            )

        # ---------- CHART PANEL ----------

        chart_panel = self.create_card(
            self.content
        )

        chart_panel.pack(
            fill="both",
            expand=True,
            pady=15
        )

        ctk.CTkLabel(
            chart_panel,
            text="Exercise Performance",
            font=("Segoe UI", 20, "bold"),
            text_color=WHITE
        ).pack(
            anchor="w",
            padx=20,
            pady=(15, 5)
        )

        if not workouts:

            ctk.CTkLabel(
                chart_panel,
                text="Complete a workout to see analytics.",
                text_color=MUTED
            ).pack(pady=50)

            return

        # ---------- PREPARE DATA ----------

        labels = [
            "Curls",
            "Squats",
            "Shoulder Press"
        ]

        values = [
            summary["total_curls"],
            summary["total_squats"],
            summary["total_presses"]
        ]

        # ---------- CREATE CHARTS ----------

        figure = Figure(
            figsize=(9, 3.8),
            dpi=100,
            facecolor=PANEL
        )

        ax1 = figure.add_subplot(121)
        ax2 = figure.add_subplot(122)

        # Exercise distribution
        ax1.bar(
            labels,
            values,
            color=[
                "#4ADE80",
                "#60A5FA",
                "#A78BFA"
            ]
        )

        ax1.set_title(
            "Total Repetitions",
            color=WHITE
        )

        ax1.set_ylabel(
            "Repetitions",
            color=MUTED
        )

        ax1.tick_params(
            axis="x",
            rotation=15,
            colors=WHITE
        )

        ax1.tick_params(
            axis="y",
            colors=MUTED
        )

        ax1.set_facecolor(PANEL)

        ax1.spines["bottom"].set_color(MUTED)
        ax1.spines["left"].set_color(MUTED)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Workout history trend
        recent = list(reversed(workouts[:7]))

        dates = [
            w["workout_date"][5:10]
            for w in recent
        ]

        totals = [
            w["curl_reps"]
            + w["squat_reps"]
            + w["press_reps"]
            for w in recent
        ]

        ax2.plot(
            dates,
            totals,
            marker="o",
            linewidth=2.5,
            color="#4ADE80"
        )

        ax2.set_title(
            "Recent Workout Activity",
            color=WHITE
        )

        ax2.set_ylabel(
            "Total Repetitions",
            color=MUTED
        )

        ax2.tick_params(
            axis="x",
            rotation=15,
            colors=WHITE
        )

        ax2.tick_params(
            axis="y",
            colors=MUTED
        )

        ax2.set_facecolor(PANEL)

        ax2.spines["bottom"].set_color(MUTED)
        ax2.spines["left"].set_color(MUTED)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        figure.tight_layout(pad=2)

        canvas = FigureCanvasTkAgg(
            figure,
            master=chart_panel
        )

        canvas.draw()

        canvas.get_tk_widget().pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )

        # ---------- RECENT WORKOUTS ----------

        recent_panel = self.create_card(
            self.content
        )

        recent_panel.pack(
            fill="x",
            pady=(0, 5)
        )

        ctk.CTkLabel(
            recent_panel,
            text="Recent Workouts",
            font=("Segoe UI", 18, "bold"),
            text_color=WHITE
        ).pack(
            anchor="w",
            padx=18,
            pady=12
        )

        for workout in workouts[:3]:

            text = (
                f"{workout['workout_date'][:10]}  |  "
                f"Curls: {workout['curl_reps']}  |  "
                f"Squats: {workout['squat_reps']}  |  "
                f"Press: {workout['press_reps']}"
            )

            ctk.CTkLabel(
                recent_panel,
                text=text,
                text_color=MUTED
            ).pack(
                anchor="w",
                padx=18,
                pady=5
            )


    # =================================================
    # AI MODEL
    # =================================================

    def show_model(self):

        self.clear_page()

        self.highlight_navigation("AI Model")

        self.page_title(
            "AI Model Performance",
            "Technical information about our custom classifier."
        )

        metrics = [
            ("Selected Classifier", "Support Vector Machine"),
            ("Mean Validation Accuracy", "84.89%"),
            ("Mean Macro F1 Score", "0.7978"),
            ("Original Training Frames", "3,946"),
            ("Temporal Movement Windows", "871"),
            ("Independent Recordings", "20"),
            ("Temporal Features", "48"),
            ("Exercise Categories", "4")
        ]

        for name, value in metrics:

            card = self.create_card(
                self.content
            )

            card.pack(
                fill="x",
                pady=5
            )

            ctk.CTkLabel(
                card,
                text=name,
                text_color=MUTED,
                font=("Segoe UI", 13)
            ).pack(
                side="left",
                padx=20,
                pady=14
            )

            ctk.CTkLabel(
                card,
                text=value,
                text_color=ACCENT,
                font=("Segoe UI", 14, "bold")
            ).pack(
                side="right",
                padx=20
            )

        ctk.CTkLabel(
            self.content,
            text=(
                "Evaluation performed using five-fold grouped "
                "cross-validation on recordings from one person. "
                "The reported accuracy is an experimental "
                "validation result, not a guarantee of real-world accuracy."
            ),
            text_color=MUTED,
            wraplength=850,
            justify="left"
        ).pack(
            anchor="w",
            pady=18
        )


# =====================================================
# RUN APPLICATION
# =====================================================

if __name__ == "__main__":

    app = FitVisionApp()

    app.mainloop()

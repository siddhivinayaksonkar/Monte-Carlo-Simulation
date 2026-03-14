"""
Monte Carlo Simulation for European Options Pricing
Uses Geometric Brownian Motion (GBM) for stock paths, compares to Black-Scholes.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
import tkinter as tk
from typing import Optional, Tuple
from tkinter import ttk, messagebox, scrolledtext
import threading


def black_scholes_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes formula for European call option."""
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0) if T <= 0 else 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def black_scholes_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes formula for European put option."""
    if T <= 0 or sigma <= 0:
        return max(K - S, 0.0) if T <= 0 else 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def monte_carlo_price(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str,
    n_paths: int = 10000,
    seed: Optional[int] = None,
) -> Tuple[float, float]:
    """
    Price European option via Monte Carlo using GBM.
    Uses single-step to expiration: S_T = S0 * exp((r - 0.5*sigma^2)*T + sigma*sqrt(T)*Z).
    Returns (price, standard_error).
    """
    if seed is not None:
        np.random.seed(seed)
    dt = T  # single step to expiration
    drift = (r - 0.5 * sigma ** 2) * dt
    vol_term = sigma * np.sqrt(dt)
    Z = np.random.standard_normal(n_paths)
    S_T = S0 * np.exp(drift + vol_term * Z)
    if option_type.lower() == "call":
        payoffs = np.maximum(S_T - K, 0.0)
    else:
        payoffs = np.maximum(K - S_T, 0.0)
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    stderr = discount * np.std(payoffs) / np.sqrt(n_paths)
    return float(price), float(stderr)


def run_simulation(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str,
    n_paths: int,
    log_callback=None,
) -> dict:
    """Run MC and Black-Scholes, return results dict and optionally log."""
    def log(msg: str):
        if log_callback:
            log_callback(msg)

    log(f"Parameters: S0={S0}, K={K}, T={T}, r={r}, sigma={sigma}, type={option_type}")
    log(f"Simulating {n_paths:,} paths (GBM)...")

    mc_price, mc_stderr = monte_carlo_price(
        S0, K, T, r, sigma, option_type, n_paths=n_paths
    )
    if option_type.lower() == "call":
        bs_price = black_scholes_call(S0, K, T, r, sigma)
    else:
        bs_price = black_scholes_put(S0, K, T, r, sigma)

    diff = mc_price - bs_price
    pct_diff = (diff / bs_price * 100) if bs_price != 0 else 0.0

    log(f"Monte Carlo price: {mc_price:.4f}  (std err: {mc_stderr:.4f})")
    log(f"Black-Scholes price: {bs_price:.4f}")
    log(f"Difference: {diff:+.4f}  ({pct_diff:+.2f}%)")

    return {
        "mc_price": mc_price,
        "mc_stderr": mc_stderr,
        "bs_price": bs_price,
        "difference": diff,
        "pct_difference": pct_diff,
    }


class OptionsPricingApp:
    """Clean black-and-white GUI for Monte Carlo options pricing."""

    BG = "#0d0d0d"
    FG = "#f2f2f2"
    ACCENT = "#ffffff"
    ENTRY_BG = "#1a1a1a"
    ENTRY_FG = "#f2f2f2"
    BORDER = "#333333"
    FONT = ("Segoe UI", 10)
    FONT_HEAD = ("Segoe UI", 11, "bold")

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Monte Carlo Options Pricing")
        self.root.configure(bg=self.BG)
        self.root.minsize(640, 560)
        self.root.geometry("720x640")

        self.results = {}
        self._build_ui()

    def _frame(self, parent, **kwargs):
        f = tk.Frame(parent, bg=self.BG, **kwargs)
        return f

    def _label(self, parent, text: str, head: bool = False, **kwargs):
        font = self.FONT_HEAD if head else self.FONT
        return tk.Label(
            parent,
            text=text,
            bg=self.BG,
            fg=self.FG,
            font=font,
            **kwargs,
        )

    def _entry(self, parent, width=12, **kwargs):
        e = tk.Entry(
            parent,
            width=width,
            bg=self.ENTRY_BG,
            fg=self.ENTRY_FG,
            insertbackground=self.FG,
            relief="flat",
            font=self.FONT,
            **kwargs,
        )
        e.configure(highlightthickness=1, highlightbackground=self.BORDER)
        return e

    def _log(self, msg: str):
        self.log_area.insert(tk.END, msg + "\n")
        self.log_area.see(tk.END)

    def _run(self):
        try:
            S0 = float(self.entries["S0"].get().strip())
            K = float(self.entries["K"].get().strip())
            T = float(self.entries["T"].get().strip())
            r = float(self.entries["r"].get().strip())
            sigma = float(self.entries["sigma"].get().strip())
            n_paths = int(self.entries["paths"].get().strip())
            option_type = self.option_var.get().strip().lower()
        except ValueError as e:
            messagebox.showerror("Invalid input", "Please enter valid numbers.")
            return
        if n_paths < 1000:
            messagebox.showwarning("Paths", "Using at least 10,000 paths is recommended.")
        if T <= 0 or sigma <= 0 or S0 <= 0 or K <= 0 or n_paths <= 0:
            messagebox.showerror("Invalid input", "S0, K, T, sigma, and paths must be positive.")
            return
        if option_type not in ("call", "put"):
            messagebox.showerror("Invalid input", "Option type must be Call or Put.")
            return

        self.log_area.delete(1.0, tk.END)
        self.run_btn.configure(state="disabled", text="Running...")
        self.result_label.configure(text="")

        def work():
            try:
                res = run_simulation(
                    S0, K, T, r, sigma, option_type, n_paths, log_callback=self._log
                )
                self.results = res
                self.root.after(0, lambda: self._on_done(res))
            except Exception as ex:
                self.root.after(0, lambda: self._on_error(str(ex)))

        threading.Thread(target=work, daemon=True).start()

    def _on_done(self, res: dict):
        self.run_btn.configure(state="normal", text="Run Simulation")
        self.result_label.configure(
            text=f"MC: {res['mc_price']:.4f}  |  BS: {res['bs_price']:.4f}  |  Diff: {res['difference']:+.4f} ({res['pct_difference']:+.2f}%)"
        )

    def _on_error(self, err: str):
        self.run_btn.configure(state="normal", text="Run Simulation")
        messagebox.showerror("Error", err)

    def _build_ui(self):
        padding = {"padx": 16, "pady": 10}

        # Header
        title = self._label(self.root, "Monte Carlo Options Pricing", head=True)
        title.pack(fill="x", padx=16, pady=(16, 0))

        sub = self._label(
            self.root,
            "Geometric Brownian Motion  ·  European options  ·  Black-Scholes benchmark",
        )
        sub.pack(fill="x", padx=16, pady=(4, 16))

        sep = tk.Frame(self.root, height=1, bg=self.BORDER)
        sep.pack(fill="x", padx=16, pady=(0, 12))

        # Main content area: left parameters, right log
        main = self._frame(self.root)
        main.pack(fill="both", expand=True, padx=8, pady=4)

        left = self._frame(main)
        left.pack(side="left", fill="y", expand=False, padx=(8, 4))

        right = self._frame(main)
        right.pack(side="left", fill="both", expand=True, padx=(4, 8))

        # Parameter grid on the left
        params = self._frame(left)
        params.pack(fill="x", **padding)

        defaults = {
            "S0": ("Spot price S₀", "100"),
            "K": ("Strike K", "100"),
            "T": ("Time to expiry (years) T", "1.0"),
            "r": ("Risk-free rate r", "0.05"),
            "sigma": ("Volatility σ", "0.2"),
            "paths": ("# paths (e.g. 10000)", "10000"),
        }
        self.entries = {}

        row_idx = 0
        for key, (label_text, val) in defaults.items():
            lbl = self._label(params, label_text)
            lbl.grid(row=row_idx, column=0, sticky="w", padx=(0, 12), pady=4)
            e = self._entry(params, width=16)
            e.insert(0, val)
            e.grid(row=row_idx, column=1, sticky="ew", pady=4)
            self.entries[key] = e
            row_idx += 1

        params.grid_columnconfigure(1, weight=1)

        # Option type row
        type_row = self._frame(left)
        type_row.pack(fill="x", padx=16, pady=(0, 8))
        self._label(type_row, "Option type").pack(side="left", padx=(0, 12))
        self.option_var = tk.StringVar(value="Call")
        for t in ("Call", "Put"):
            rb = tk.Radiobutton(
                type_row,
                text=t,
                variable=self.option_var,
                value=t,
                bg=self.BG,
                fg=self.FG,
                selectcolor=self.ENTRY_BG,
                activebackground=self.BG,
                activeforeground=self.FG,
                font=self.FONT,
            )
            rb.pack(side="left", padx=(0, 16))

        # Run button under parameters
        btn_frame = self._frame(left)
        btn_frame.pack(fill="x", **padding)
        self.run_btn = tk.Button(
            btn_frame,
            text="Run Simulation",
            command=self._run,
            bg=self.ACCENT,
            fg=self.BG,
            font=self.FONT,
            relief="flat",
            padx=20,
            pady=8,
            cursor="hand2",
        )
        self.run_btn.pack(side="left", pady=(4, 0))

        self.result_label = self._label(self.root, "")
        self.result_label.pack(fill="x", padx=16, pady=(0, 8), anchor="w")

        # Log on the right
        self._label(right, "Simulation log", head=True).pack(
            padx=16, pady=(8, 4), anchor="w"
        )
        log_frame = self._frame(right)
        log_frame.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self.log_area = scrolledtext.ScrolledText(
            log_frame,
            height=12,
            bg=self.ENTRY_BG,
            fg=self.FG,
            insertbackground=self.FG,
            relief="flat",
            font=("Consolas", 9),
        )
        self.log_area.pack(fill="both", expand=True)
        self.log_area.configure(highlightthickness=0)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = OptionsPricingApp()
    app.run()

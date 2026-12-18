#!/usr/bin/env python3
"""
Generate the short 6-slide presentation for ex07:
"Nine Squares, 214 Nonzero Weights: Compiling Provably Perfect Tic-Tac-Toe into a 2,362-Parameter Transformer"
Theme: Editorial Parchment & Indigo (matching Transformers as a Programming Paradigm).
Format: Punchy 6-slide lightning deck (~5 min), math-light, visual 3x3 boards, brief bullet-cue notes.

Usage:
    uv run --with python-pptx python3 build_slides.py
"""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ---------------------------------------------------------------------------
# Editorial Parchment & Indigo Palette (zero terracotta)
# ---------------------------------------------------------------------------
BG_IVORY    = RGBColor(0xFB, 0xFB, 0xF8)  # #FBFBF8 warm ivory slide canvas
SURFACE     = RGBColor(0xFF, 0xFF, 0xFF)  # #FFFFFF crisp card white
TINT_INDIGO = RGBColor(0xEE, 0xF2, 0xFF)  # #EEF2FF soft periwinkle tint
TINT_STONE  = RGBColor(0xF4, 0xF4, 0xF1)  # #F4F4F1 subtle warm stone tint
BORDER      = RGBColor(0xD6, 0xD3, 0xD1)  # #D6D3D1 warm stone hairline
INK         = RGBColor(0x1F, 0x29, 0x37)  # #1F2937 espresso-charcoal
MUTED       = RGBColor(0x57, 0x53, 0x4E)  # #57534E warm stone gray
ACCENT      = RGBColor(0x37, 0x30, 0xA3)  # #3730A3 deep indigo
ACCENT_2    = RGBColor(0x4F, 0x46, 0xE5)  # #4F46E5 royal indigo
SLATE_DARK  = RGBColor(0x33, 0x41, 0x55)  # #334155 cool slate
TEAL_OK     = RGBColor(0x0F, 0x76, 0x6E)  # #0F766E muted academic teal
TINT_TEAL   = RGBColor(0xF0, 0xFD, 0xFA)  # #F0FDFA soft seafoam tint
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)

FONT_SERIF = "Georgia"
FONT_SANS  = "Arial"
FONT_MONO  = "Courier New"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL_SLIDES = 6

OUT_PATH = Path(__file__).parent / "compiling-perfect-tic-tac-toe.pptx"


# ---------------------------------------------------------------------------
# Helper primitives
# ---------------------------------------------------------------------------
def new_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def add_blank_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG_IVORY
    return slide


def set_notes(slide, cues: list[str]):
    tf = slide.notes_slide.notes_text_frame
    tf.text = "\n".join(f"• {c}" for c in cues)


def add_rect(slide, left, top, width, height, fill_rgb=None, line_rgb=None, line_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, left, top, width, height)
    if rounded:
        try:
            shape.adjustments[0] = 0.06
        except Exception:
            pass
    if fill_rgb is not None:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_rgb
    else:
        shape.fill.background()
    if line_rgb is not None:
        shape.line.color.rgb = line_rgb
        shape.line.width = Pt(line_pt)
    else:
        shape.line.fill.background()
    return shape


def add_textbox(slide, left, top, width, height, text="", font_name=FONT_SANS,
                font_size=14, bold=False, italic=False, color=INK,
                align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.25):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    if text:
        run = p.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def add_rich_bullets(slide, left, top, width, height, items: list[tuple[str, str]],
                     font_size=14.5, space_after=11, bullet_char="▪ "):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.28

        r_bul = p.add_run()
        r_bul.text = bullet_char
        r_bul.font.name = FONT_SANS
        r_bul.font.size = Pt(font_size)
        r_bul.font.bold = True
        r_bul.font.color.rgb = ACCENT

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_SANS
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = ACCENT

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_SANS
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = INK
    return tb


def add_callout_box(slide, left, top, width, height, label: str, body: str,
                    fill_rgb=TINT_INDIGO, accent_rgb=ACCENT,
                    body_font=FONT_SANS, body_size=13.5, body_italic=False):
    add_rect(slide, left, top, width, height, fill_rgb=fill_rgb, line_rgb=BORDER, line_pt=0.75)
    add_rect(slide, left, top, Inches(0.07), height, fill_rgb=accent_rgb)
    tb = slide.shapes.add_textbox(left + Inches(0.18), top + Inches(0.10),
                                  width - Inches(0.28), height - Inches(0.16))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    if label:
        p0 = tf.paragraphs[0]
        p0.space_after = Pt(4)
        r0 = p0.add_run()
        r0.text = label.upper()
        r0.font.name = FONT_MONO
        r0.font.size = Pt(9.5)
        r0.font.bold = True
        r0.font.color.rgb = accent_rgb
        p1 = tf.add_paragraph()
    else:
        p1 = tf.paragraphs[0]

    p1.line_spacing = 1.25
    r1 = p1.add_run()
    r1.text = body
    r1.font.name = body_font
    r1.font.size = Pt(body_size)
    r1.font.italic = body_italic
    r1.font.color.rgb = INK


def add_editorial_chrome(slide, slide_num: int, kicker: str, title: str, subtitle: str = ""):
    add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.06), fill_rgb=ACCENT)

    pill_w = Inches(min(max(len(kicker) * 0.095 + 0.35, 2.2), 5.8))
    add_rect(slide, Inches(0.65), Inches(0.32), pill_w, Inches(0.28), fill_rgb=TINT_INDIGO, rounded=True)
    add_textbox(slide, Inches(0.73), Inches(0.33), pill_w - Inches(0.16), Inches(0.26),
                text=kicker.upper(), font_name=FONT_MONO, font_size=9.5, bold=True, color=ACCENT,
                valign=MSO_ANCHOR.MIDDLE)

    add_textbox(slide, Inches(0.65), Inches(0.66), Inches(12.0), Inches(0.55),
                text=title, font_name=FONT_SERIF, font_size=26, bold=True, color=INK)

    header_rule_y = Inches(1.26)
    if subtitle:
        add_textbox(slide, Inches(0.65), Inches(1.18), Inches(12.0), Inches(0.34),
                    text=subtitle, font_name=FONT_SANS, font_size=13.5, color=MUTED)
        header_rule_y = Inches(1.56)

    add_rect(slide, Inches(0.65), header_rule_y, Inches(12.03), Inches(0.022), fill_rgb=INK)

    add_rect(slide, Inches(0.65), Inches(6.95), Inches(12.03), Inches(0.012), fill_rgb=BORDER)
    add_textbox(slide, Inches(0.65), Inches(7.02), Inches(8.8), Inches(0.30),
                text="Nine Squares, 214 Nonzero Weights  ·  Compiled Tic-Tac-Toe Transformer (ex07)",
                font_name=FONT_SANS, font_size=10, color=MUTED)
    add_textbox(slide, Inches(11.3), Inches(7.02), Inches(1.38), Inches(0.30),
                text=f"{slide_num:02d} / {TOTAL_SLIDES:02d}",
                font_name=FONT_MONO, font_size=10.5, bold=True, color=ACCENT,
                align=PP_ALIGN.RIGHT)


def draw_ttt_board(slide, left, top, cell_size_in, cells):
    gap = 0.08
    for idx, c in enumerate(cells):
        r, col = divmod(idx, 3)
        x = left + Inches(col * (cell_size_in + gap))
        y = top + Inches(r * (cell_size_in + gap))
        sz = Inches(cell_size_in)
        add_rect(slide, x, y, sz, sz,
                 fill_rgb=c.get("fill", BG_IVORY),
                 line_rgb=c.get("border", BORDER),
                 line_pt=c.get("border_pt", 1.1),
                 rounded=True)
        has_sub = bool(c.get("sub"))
        main_h = sz * 0.58 if has_sub else sz
        main_y = y + Inches(0.06) if has_sub else y
        add_textbox(slide, x, main_y, sz, main_h,
                    text=c["main"], font_name=FONT_SERIF,
                    font_size=c.get("main_size", 24), bold=True,
                    color=c.get("main_color", INK),
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        if has_sub:
            add_textbox(slide, x + Inches(0.04), y + sz * 0.62, sz - Inches(0.08), sz * 0.34,
                        text=c["sub"], font_name=FONT_MONO,
                        font_size=c.get("sub_size", 9.5), bold=True,
                        color=c.get("sub_color", MUTED),
                        align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


# ---------------------------------------------------------------------------
# 6 Punchy Slides
# ---------------------------------------------------------------------------
def slide_01_title(prs):
    slide = add_blank_slide(prs)
    add_rect(slide, Inches(0), Inches(0), Inches(0.24), SLIDE_H, fill_rgb=ACCENT)
    add_rect(slide, Inches(0.24), Inches(0), SLIDE_W - Inches(0.24), Inches(0.05), fill_rgb=TINT_INDIGO)

    add_rect(slide, Inches(1.05), Inches(1.15), Inches(4.55), Inches(0.34), fill_rgb=TINT_INDIGO, rounded=True)
    add_textbox(slide, Inches(1.18), Inches(1.17), Inches(4.30), Inches(0.30),
                text="CASE STUDY · COMPILED TRANSFORMERS (EX07)",
                font_name=FONT_MONO, font_size=10.5, bold=True, color=ACCENT, valign=MSO_ANCHOR.MIDDLE)

    add_textbox(slide, Inches(1.05), Inches(1.72), Inches(10.8), Inches(1.55),
                text="Nine Squares,\n214 Nonzero Weights",
                font_name=FONT_SERIF, font_size=46, bold=True, color=INK, line_spacing=1.10)

    add_textbox(slide, Inches(1.05), Inches(3.48), Inches(10.5), Inches(0.65),
                text="Compiling Provably Perfect Tic-Tac-Toe into a 2,362-Parameter Transformer",
                font_name=FONT_SANS, font_size=21, color=ACCENT)

    add_rect(slide, Inches(1.05), Inches(4.28), Inches(3.2), Inches(0.035), fill_rgb=ACCENT)

    add_textbox(slide, Inches(1.05), Inches(4.54), Inches(9.8), Inches(0.78),
                text="No gradient descent. No lookup table. No tree search. Just four transparent layers of "
                     "spatial reasoning that play perfect X and O in ~9.2 kilobytes.",
                font_name=FONT_SANS, font_size=15.5, color=MUTED, line_spacing=1.35)

    stats = [
        ("0", "Training Steps"),
        ("2,362", "Total Params (~9.2 KB)"),
        ("214", "Nonzero Weights (9.1%)"),
        ("0 Losses", "Across All 4,520 States"),
    ]
    for i, (big, lbl) in enumerate(stats):
        sx = Inches(1.05 + i * 2.90)
        add_rect(slide, sx, Inches(5.65), Inches(2.68), Inches(1.05), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
        add_rect(slide, sx, Inches(5.65), Inches(2.68), Inches(0.06), fill_rgb=ACCENT if i % 2 == 0 else ACCENT_2)
        add_textbox(slide, sx + Inches(0.14), Inches(5.80), Inches(2.40), Inches(0.42),
                    text=big, font_name=FONT_SERIF, font_size=21, bold=True, color=ACCENT)
        add_textbox(slide, sx + Inches(0.14), Inches(6.24), Inches(2.40), Inches(0.32),
                    text=lbl, font_name=FONT_SANS, font_size=11.5, color=MUTED)

    set_notes(slide, [
        "Concrete companion demo: flashing a bitstream onto the 'Soft FPGA' transformer.",
        "Zero training, 214 nonzero weights, provably perfect X and O.",
    ])


def slide_02_why_and_board(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 2,
        kicker="01 · Glass-Box Setup",
        title="Why a Child's Game? Turning a Black Box into Glass",
        subtitle="Everyone already knows Tic-Tac-Toe—so every attention head and threshold becomes immediately legible."
    )

    # Left: Why + Input/Output + Geometry
    add_callout_box(
        slide, Inches(0.65), Inches(1.88), Inches(6.25), Inches(0.92),
        label="Single Forward Pass (No Search, No Turn Prompt)",
        body='9 board tokens ("1"–"9", "X", "O")   →   9 move scores   →   argmax',
        fill_rgb=TINT_INDIGO, accent_rgb=ACCENT, body_font=FONT_MONO, body_size=12.5
    )

    add_rich_bullets(
        slide, Inches(0.65), Inches(3.00), Inches(6.25), Inches(2.55),
        [
            ("Not memorization:", "Nobody memorizes 4,520 grids—you see lines, threats, and forks. So does this transformer."),
            ("Native 2D geometry:", "Each square knows its row, column, and diagonals—giving natural gravity (Center > Corner > Edge) before Layer 0 runs."),
            ("19-register residual stream:", "Dead scratch channels are wiped and recycled across layers; zero LayerNorms preserve exact counts."),
        ],
        font_size=14.5, space_after=12
    )

    add_callout_box(
        slide, Inches(0.65), Inches(5.72), Inches(6.25), Inches(0.92),
        label="",
        body="Absurd overkill on purpose: when you can trace a fork defense straight to one head and one ReLU, the architecture stops feeling mysterious.",
        fill_rgb=SURFACE, accent_rgb=ACCENT, body_font=FONT_SANS, body_size=13, body_italic=True
    )

    # Right: Visual 3x3 Positional Gravity Board
    add_rect(slide, Inches(7.22), Inches(1.88), Inches(5.46), Inches(4.76), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(7.46), Inches(2.06), Inches(5.0), Inches(0.28),
                text="BUILT-IN 2D GRAVITY (DIAGONAL COUNT)", font_name=FONT_MONO, font_size=9.5, bold=True, color=MUTED)

    gravity_cells = [
        {"main": "1", "sub": "corner +4", "fill": TINT_INDIGO, "border": ACCENT_2, "main_color": ACCENT, "sub_color": ACCENT},
        {"main": "2", "sub": "edge  0",   "fill": BG_IVORY,    "border": BORDER,   "main_color": MUTED,  "sub_color": MUTED},
        {"main": "3", "sub": "corner +4", "fill": TINT_INDIGO, "border": ACCENT_2, "main_color": ACCENT, "sub_color": ACCENT},
        {"main": "4", "sub": "edge  0",   "fill": BG_IVORY,    "border": BORDER,   "main_color": MUTED,  "sub_color": MUTED},
        {"main": "5", "sub": "CENTER +8", "fill": ACCENT,      "border": ACCENT,   "main_color": WHITE,  "sub_color": TINT_INDIGO, "border_pt": 1.6},
        {"main": "6", "sub": "edge  0",   "fill": BG_IVORY,    "border": BORDER,   "main_color": MUTED,  "sub_color": MUTED},
        {"main": "7", "sub": "corner +4", "fill": TINT_INDIGO, "border": ACCENT_2, "main_color": ACCENT, "sub_color": ACCENT},
        {"main": "8", "sub": "edge  0",   "fill": BG_IVORY,    "border": BORDER,   "main_color": MUTED,  "sub_color": MUTED},
        {"main": "9", "sub": "corner +4", "fill": TINT_INDIGO, "border": ACCENT_2, "main_color": ACCENT, "sub_color": ACCENT},
    ]
    draw_ttt_board(slide, Inches(8.18), Inches(2.48), 1.12, gravity_cells)

    add_textbox(slide, Inches(7.46), Inches(6.14), Inches(5.0), Inches(0.40),
                text="Center sits on 2 diagonals; corners on 1; edges on 0. Occupied = −500,000.",
                font_name=FONT_SANS, font_size=11.5, italic=True, color=MUTED, align=PP_ALIGN.CENTER)

    set_notes(slide, [
        "Set up the glass-box premise: 9 tokens in, 9 scores out, zero search.",
        "Point out how simply counting diagonals gives Center > Corner > Edge for free.",
    ])


def slide_03_four_layers(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 3,
        kicker="02 · Four Layers of Thought",
        title="Four Layers = Four Human Questions",
        subtitle="Each layer maps directly onto one recognizable step of how a human reads the board."
    )

    layers = [
        ("LAYER 0", "“Whose turn is it?”", "Perspective Switch",
         "1 uniform global head counts X vs O.\n\n3-unit FFN flips X/O into Me/Opp in place so Layers 1–3 play both sides identically."),
        ("LAYER 1", "“What's on my lines?”", "Local Line Scan",
         "4 local-line heads listen only to each square's row, col & diagonals.\n\nPacks both players into 1 scalar per line; spots wins (+50k), blocks (+10k), & open lines."),
        ("LAYER 2", "“Where are the forks?”", "Zero Attention!",
         "No attention needed—just an 8-unit FFN!\n\nSpots empty squares on ≥2 open lines (my forks +2k, opp forks) and wipes scratch registers."),
        ("LAYER 3", "“Is this a trap?”", "Double-Fork Defense",
         "Reuses Layer 1's tied line-attention weights.\n\nDistinguishes a single-fork block (+1k) from a double-fork forcing defense (+25)."),
    ]

    for i, (tag, question, role, desc) in enumerate(layers):
        x = Inches(0.65 + i * 3.06)
        add_rect(slide, x, Inches(1.94), Inches(2.85), Inches(4.35), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
        add_rect(slide, x, Inches(1.94), Inches(2.85), Inches(0.08), fill_rgb=ACCENT if i % 2 == 0 else ACCENT_2)

        add_textbox(slide, x + Inches(0.18), Inches(2.14), Inches(2.50), Inches(0.28),
                    text=tag, font_name=FONT_MONO, font_size=10.5, bold=True, color=ACCENT)
        add_textbox(slide, x + Inches(0.18), Inches(2.48), Inches(2.50), Inches(0.68),
                    text=question, font_name=FONT_SERIF, font_size=16.5, bold=True, italic=True, color=INK, line_spacing=1.18)

        add_rect(slide, x + Inches(0.18), Inches(3.26), Inches(2.49), Inches(0.36), fill_rgb=TINT_INDIGO, rounded=True)
        add_textbox(slide, x + Inches(0.22), Inches(3.28), Inches(2.41), Inches(0.32),
                    text=role, font_name=FONT_MONO, font_size=9.5, bold=True, color=ACCENT,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

        add_textbox(slide, x + Inches(0.18), Inches(3.78), Inches(2.50), Inches(2.35),
                    text=desc, font_name=FONT_SANS, font_size=12.5, color=MUTED, line_spacing=1.28)

        if i < 3:
            add_textbox(slide, x + Inches(2.85), Inches(3.85), Inches(0.22), Inches(0.45),
                        text="→", font_name=FONT_SERIF, font_size=16, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)

    add_textbox(slide, Inches(0.65), Inches(6.46), Inches(12.03), Inches(0.34),
                text="4 layers · d_model = 19 · 32 FFN units · 4 weight-tied heads · 100% position-invariant.",
                font_name=FONT_MONO, font_size=10.5, bold=True, color=MUTED, align=PP_ALIGN.CENTER)

    set_notes(slide, [
        "Walk left-to-right: perspective switch → local lines → forks (zero attention!) → trap defense.",
        "Mention register reuse in Layer 2 and weight-tying in Layer 3 as neat engineering tricks.",
    ])


def slide_04_trap_demo(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 4,
        kicker="03 · The Hardest Move in the Game",
        title="Breaking the Opposite-Corner Trap Without Search",
        subtitle="Blocking one corner hands X the other—so Layer 3 finds a forcing edge whose reply isn't a trap."
    )

    add_rich_bullets(
        slide, Inches(0.65), Inches(1.94), Inches(5.85), Inches(3.55),
        [
            ("The classic setup:", "O takes center (5); X takes opposite corners 1 & 9. X now threatens TWO forks at 3 and 7."),
            ("Why greedy defense loses:", "Block corner 3 → X plays 7 and wins. Block corner 7 → X plays 3 and wins."),
            ("How Layer 3 solves it:", "Counts total opponent forks (2), checks each of O's open lines via tied attention, and scores edges whose forced reply square (e.g. 8) is NOT an opponent fork."),
            ("Result:", "With zero lookahead tree, the transformer calmly replies 2—forcing X to defend at 8 and breaking the trap."),
        ],
        font_size=14.5, space_after=12
    )

    add_callout_box(
        slide, Inches(0.65), Inches(5.68), Inches(5.85), Inches(0.96),
        label="Priority Ladder (One Output Channel)",
        body="Win (+50k) > Block (+10k) > My Fork (+2k) > 1-Fork Block (+1k) > Safe Force (+25) > Center (+8) > Corner (+4) > Edge (0)",
        fill_rgb=TINT_INDIGO, accent_rgb=ACCENT, body_font=FONT_MONO, body_size=10.5
    )

    # Right: Visual 3x3 Opposite-Corner Trap Board
    add_rect(slide, Inches(6.85), Inches(1.90), Inches(5.83), Inches(4.76), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(7.10), Inches(2.08), Inches(5.35), Inches(0.28),
                text="OPPOSITE-CORNER TRAP · O TO MOVE", font_name=FONT_MONO, font_size=10, bold=True, color=MUTED)

    trap_cells = [
        {"main": "X", "sub": "opp",       "fill": TINT_STONE,  "border": SLATE_DARK, "main_color": SLATE_DARK, "sub_color": MUTED},
        {"main": "2", "sub": "SAFE +25!", "fill": TEAL_OK,     "border": TEAL_OK,    "main_color": WHITE,      "sub_color": TINT_TEAL, "border_pt": 1.8},
        {"main": "3", "sub": "TRAP FORK", "fill": TINT_INDIGO, "border": ACCENT,     "main_color": ACCENT,     "sub_color": ACCENT, "border_pt": 1.4},
        {"main": "4", "sub": "safe +25",  "fill": TINT_TEAL,   "border": TEAL_OK,    "main_color": TEAL_OK,    "sub_color": TEAL_OK},
        {"main": "O", "sub": "me",        "fill": ACCENT,      "border": ACCENT,     "main_color": WHITE,      "sub_color": TINT_INDIGO},
        {"main": "6", "sub": "safe +25",  "fill": TINT_TEAL,   "border": TEAL_OK,    "main_color": TEAL_OK,    "sub_color": TEAL_OK},
        {"main": "7", "sub": "TRAP FORK", "fill": TINT_INDIGO, "border": ACCENT,     "main_color": ACCENT,     "sub_color": ACCENT, "border_pt": 1.4},
        {"main": "8", "sub": "safe +25",  "fill": TINT_TEAL,   "border": TEAL_OK,    "main_color": TEAL_OK,    "sub_color": TEAL_OK},
        {"main": "X", "sub": "opp",       "fill": TINT_STONE,  "border": SLATE_DARK, "main_color": SLATE_DARK, "sub_color": MUTED},
    ]
    draw_ttt_board(slide, Inches(7.98), Inches(2.50), 1.12, trap_cells)

    add_textbox(slide, Inches(7.10), Inches(6.14), Inches(5.35), Inches(0.42),
                text="Playing edge 2 forces X to block at 8 (safe) — never letting X take 3 or 7!",
                font_name=FONT_SANS, font_size=12, italic=True, color=MUTED, align=PP_ALIGN.CENTER)

    set_notes(slide, [
        "This is the 'aha!' moment of the talk—everyone recognizes the opposite-corner trap.",
        "Emphasize: no minimax search at runtime, just a single forward pass through 4 layers.",
    ])


def slide_05_size_and_proof(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 5,
        kicker="04 · Compression & Exhaustive Proof",
        title="16.8× Smaller, and Verified Against Every Possible Game",
        subtitle="Squeezing the architecture uncovered cleaner symmetries—and minimax confirms 100% perfection."
    )

    # Left: Compression funnel
    add_rect(slide, Inches(0.65), Inches(1.90), Inches(5.25), Inches(4.78), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(0.90), Inches(2.08), Inches(4.75), Inches(0.28),
                text="COMPRESSION JOURNEY", font_name=FONT_MONO, font_size=10, bold=True, color=MUTED)

    funnel = [
        ("Naive 8-Line Broadcast", "39,624 params", "Global lines, no register reuse", TINT_STONE, SLATE_DARK),
        ("Local Lines + Packing + Tied Attn", "2,362 params", "16.8× smaller · d_model = 19 · ~9.2 KB", TINT_INDIGO, ACCENT),
        ("Nonzero Compiled Weights", "214 weights", "9.1% density · smaller than an app icon", ACCENT, WHITE),
    ]
    for i, (label, num, sub, fill_c, text_c) in enumerate(funnel):
        y = Inches(2.52 + i * 1.34)
        add_rect(slide, Inches(0.90), y, Inches(4.75), Inches(1.06), fill_rgb=fill_c, line_rgb=BORDER, line_pt=0.8, rounded=True)
        add_textbox(slide, Inches(1.10), y + Inches(0.10), Inches(4.35), Inches(0.26),
                    text=label, font_name=FONT_MONO, font_size=9.5, bold=True,
                    color=TINT_INDIGO if text_c == WHITE else MUTED)
        add_textbox(slide, Inches(1.10), y + Inches(0.34), Inches(4.35), Inches(0.38),
                    text=num, font_name=FONT_SERIF, font_size=19.5, bold=True,
                    color=WHITE if text_c == WHITE else ACCENT)
        add_textbox(slide, Inches(1.10), y + Inches(0.74), Inches(4.35), Inches(0.26),
                    text=sub, font_name=FONT_SANS, font_size=11,
                    color=TINT_INDIGO if text_c == WHITE else MUTED)
        if i < 2:
            add_textbox(slide, Inches(0.90), y + Inches(1.06), Inches(4.75), Inches(0.26),
                        text="↓", font_name=FONT_SANS, font_size=12, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)

    # Right: 3 Verification Proof Cards stacked cleanly
    proofs = [
        ("0 Losses (as X & as O)",
         "Tested against every legal opponent move sequence from the empty board. 100% minimax-optimal—never misses a forced win."),
        ("4,520 / 4,520 Reachable States",
         "Batched evaluation of every reachable non-terminal board—including bizarre mid-game openings. 0 illegal moves, 0 losing blunders."),
        ("0.34 s Exhaustive CPU Audit",
         "Confirmed 0 LayerNorm modules, 100% frozen compiled parameters, and exact agreement with a memoized minimax oracle."),
    ]
    for i, (head, desc) in enumerate(proofs):
        y = Inches(1.90 + i * 1.64)
        add_rect(slide, Inches(6.22), y, Inches(6.46), Inches(1.46), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
        add_rect(slide, Inches(6.22), y, Inches(0.09), Inches(1.46), fill_rgb=TEAL_OK if i < 2 else ACCENT)
        add_textbox(slide, Inches(6.50), y + Inches(0.14), Inches(6.0), Inches(0.36),
                    text=head, font_name=FONT_SERIF, font_size=16.5, bold=True, color=TEAL_OK if i < 2 else ACCENT)
        add_textbox(slide, Inches(6.50), y + Inches(0.54), Inches(6.0), Inches(0.82),
                    text=desc, font_name=FONT_SANS, font_size=13, color=INK, line_spacing=1.26)

    set_notes(slide, [
        "Note how shrinking the model forced better abstractions: local-line heads, base-4 packing, register reuse, weight tying.",
        "No benchmark sampling—tested against every possible reality of Tic-Tac-Toe in a third of a second.",
    ])


def slide_06_closing(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 6,
        kicker="05 · Takeaway",
        title="What 214 Numbers Mean",
        subtitle="Transformers aren't just vast statistical clouds—they are a lucid medium for structured thought."
    )

    add_callout_box(
        slide, Inches(0.65), Inches(1.90), Inches(12.03), Inches(1.34),
        label="The Quiet Payoff",
        body="“Type 1 and 9 at a terminal to spring the oldest childhood trap in the book, and watch 214 frozen numbers calmly reply 2. You know why it answered 2. You can hold the entire mind of the machine in your head at once.”",
        fill_rgb=TINT_INDIGO, accent_rgb=ACCENT, body_font=FONT_SERIF, body_size=16.5, body_italic=True
    )

    pillars = [
        ("01", "Exact, Small, & Transparent",
         "Intelligence inside a transformer doesn't have to be approximate and billion-parameter huge—it can be exact, structural, and fit in 9.2 KB."),
        ("02", "Compression Reveals Symmetry",
         "Pushing for the smallest possible transformer peeled away assumptions until the game's true geometry and symmetries stood out."),
        ("03", "A Programming Medium",
         "Proof by construction that transformers can be programmed directly—not only trained in the dark."),
    ]
    for i, (num, head, body) in enumerate(pillars):
        x = Inches(0.65 + i * 4.10)
        add_rect(slide, x, Inches(3.54), Inches(3.83), Inches(2.54), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
        add_rect(slide, x, Inches(3.54), Inches(3.83), Inches(0.07), fill_rgb=ACCENT)
        add_textbox(slide, x + Inches(0.20), Inches(3.74), Inches(0.75), Inches(0.38),
                    text=num, font_name=FONT_MONO, font_size=18, bold=True, color=ACCENT)
        add_textbox(slide, x + Inches(0.20), Inches(4.18), Inches(3.43), Inches(0.42),
                    text=head, font_name=FONT_SERIF, font_size=15, bold=True, color=INK)
        add_textbox(slide, x + Inches(0.20), Inches(4.68), Inches(3.43), Inches(1.25),
                    text=body, font_name=FONT_SANS, font_size=12.5, color=MUTED, line_spacing=1.28)

    add_rect(slide, Inches(0.65), Inches(6.26), Inches(12.03), Inches(0.54), fill_rgb=TINT_STONE, line_rgb=BORDER, line_pt=0.7, rounded=True)
    add_textbox(slide, Inches(0.82), Inches(6.32), Inches(11.7), Inches(0.42),
                text="Live Demo & Code:  poyaysis/ex07/chat_ttt.py  ·  tictactoe_transformer.py  ·  tests/test_ex07.py",
                font_name=FONT_MONO, font_size=10.5, bold=True, color=ACCENT, valign=MSO_ANCHOR.MIDDLE)

    set_notes(slide, [
        "Great cue to jump into the live terminal REPL (chat_ttt.py) and let someone try to beat it!",
    ])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    prs = new_presentation()
    for fn in [
        slide_01_title,
        slide_02_why_and_board,
        slide_03_four_layers,
        slide_04_trap_demo,
        slide_05_size_and_proof,
        slide_06_closing,
    ]:
        fn(prs)

    prs.save(OUT_PATH)
    print(f"Saved {len(prs.slides)}-slide presentation to: {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

"""Запуск усієї роботи: python -m sip_rgr.run_all [--part1] [--part2]. Рисунки -> figures/, метрики -> results/."""
import argparse

from . import run_part1, run_part2


def main() -> None:
    parser = argparse.ArgumentParser(description="РГР, варіант 2: фільтр мовного діапазону та розпізнавання номерних знаків")
    parser.add_argument("--part1", action="store_true", help="лише частина 1 (одновимірний сигнал і НІХ-фільтр)")
    parser.add_argument("--part2", action="store_true", help="лише частина 2 (зображення, номерний знак)")
    args = parser.parse_args()
    both = not (args.part1 or args.part2)
    if args.part1 or both:
        r1 = run_part1.main()
        print(f"[частина 1] SNR: {r1['filtering']['snr_in_db']:.1f} -> {r1['filtering']['snr_out_causal_db']:.1f} дБ; "
              f"стійкий: {r1['design']['stability']['stable']}")
    if args.part2 or both:
        r2 = run_part2.main()
        print(f"[частина 2] номер: {r2['recognition_main']['template']} (істина {r2['recognition_main']['truth']}); "
              f"точність експерименту: {r2['experiment']['overall']}")


if __name__ == "__main__":
    main()

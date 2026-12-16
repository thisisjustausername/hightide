import multiprocessing as mp

from src.robustness_test.monte_carlo_all_backpropagation.monte_carlo_simple import main

parameters = [
    # ('angle', (-10, 10), 2),
    ('wavelength', (-2, 2), 0.4),
    ('amplitude', (-1.5, 1.5), 0.3),
    ('period', (-2, 2), 0.4)
]


if __name__ == '__main__':
    procs = [
        mp.Process(target=main, args=param) for param in parameters
    ]

    for p in procs:
        p.start()
    for p in procs:
        p.join()

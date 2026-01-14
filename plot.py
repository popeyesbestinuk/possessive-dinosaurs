import os
import numpy as np
import matplotlib.pyplot as plt


def plot_acc(ys):
    y = np.asarray(ys).mean(axis=0)
    x = np.linspace(0, 1000, num=len(y))
    plt.plot(x, y)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlim(0, 1000)
    plt.ylim(80, 100)
    plt.xticks(np.arange(0, 1001, 100))
    plt.yticks(np.arange(80, 101, 2))


def save_acc(ys, filename, directory='test'):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    np.savetxt(path, np.asarray(ys), delimiter=' ')


def load_acc(filename, directory='test'):
    path = os.path.join(directory, filename)
    return np.loadtxt(path, delimiter=' ')


def plot_acc_filled(ys_b, ys_d, label):
    ys_b = np.asarray(ys_b)
    ys_d = np.asarray(ys_d)
    x = np.linspace(0, 1000, num=ys_b.shape[1])

    plt.plot(x, ys_b.mean(axis=0), color='red', label=label)
    plt.fill_between(x, ys_b.min(axis=0), ys_b.max(axis=0), color='red', alpha=0.2)
    plt.plot(x, ys_d.mean(axis=0), color='blue', label=f'Deterministic {label}')
    plt.fill_between(x, ys_d.min(axis=0), ys_d.max(axis=0), color='blue', alpha=0.2)

    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlim(0, 1000)
    plt.ylim(80, 100)
    plt.xticks(np.arange(0, 1001, 100))
    plt.yticks(np.arange(80, 101, 2))
    plt.tight_layout()
    plt.legend()
    plt.show()


def plot_acc_novel(ys_b, ys_d, ys_n, label):
    ys_b = np.asarray(ys_b)
    ys_d = np.asarray(ys_d)
    ys_n = np.asarray(ys_n)
    x = np.linspace(0, 1000, num=ys_b.shape[1])

    plt.plot(x, ys_b.mean(axis=0), color='red', label=label)
    plt.fill_between(x, ys_b.min(axis=0), ys_b.max(axis=0), color='red', alpha=0.2)
    plt.plot(x, ys_d.mean(axis=0), color='blue', label=f'Deterministic {label}')
    plt.fill_between(x, ys_d.min(axis=0), ys_d.max(axis=0), color='blue', alpha=0.2)
    plt.plot(x, ys_n.mean(axis=0), color='green', label=f'No Reset {label}')
    plt.fill_between(x, ys_n.min(axis=0), ys_n.max(axis=0), color='green', alpha=0.2)

    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlim(0, 1000)
    plt.ylim(80, 100)
    plt.xticks(np.arange(0, 1001, 100))
    plt.yticks(np.arange(80, 101, 2))
    plt.tight_layout()
    plt.legend()
    plt.show()


test_dir = 'test'
entropy_bayesian_acc = load_acc('entropy_bayesian_early_stop_acc.txt')
entropy_det_acc = load_acc('entropy_det_early_stop_acc.txt')
entropy_novel_acc = load_acc('entropy_bayesian_no_reset_acc.txt')
bald_bayesian_acc = load_acc('bald_bayesian_early_stop_acc.txt')
bald_det_acc = load_acc('bald_det_early_stop_acc.txt')
bald_novel_acc = load_acc('bald_bayesian_no_reset_acc.txt')
var_ratios_bayesian_acc = load_acc('var_ratios_bayesian_early_stop_acc.txt')
var_ratios_det_acc = load_acc('var_ratios_det_early_stop_acc.txt')
var_ratios_novel_acc = load_acc('var_ratios_bayesian_no_reset_acc.txt')
mean_std_bayesian_acc = load_acc('mean_std_bayesian_acc_unbiased.txt')
random_bayesian_acc = load_acc('random_bayesian_acc.txt')

def acquisition_comparison():
    x = np.linspace(0, 1000, num=101)

    plt.plot(x, entropy_bayesian_acc.mean(axis=0), label='Max Entropy')
    plt.plot(x, bald_bayesian_acc.mean(axis=0), label='BALD')
    plt.plot(x, var_ratios_bayesian_acc.mean(axis=0), label='Var Ratios')
    plt.plot(x, mean_std_bayesian_acc.mean(axis=0), label='Mean STD')
    plt.plot(x, random_bayesian_acc.mean(axis=0), label="Random")

    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlim(0, 1000)
    plt.ylim(80, 100)
    plt.xticks(np.arange(0, 1001, 100))
    plt.yticks(np.arange(80, 101, 2))
    plt.tight_layout()
    plt.legend()
    plt.show()


def acquisition_count():
    def error10(acc):
        ns = []
        for ac in acc:
            i = 0
            while i < len(ac) and ac[i] < 90:
                i += 1
            ns.append(i*10)
        return round(sum(ns)/len(ns))

    def error5(acc):
        ns = []
        for ac in acc:
            i = 0
            while i < len(ac) and ac[i] < 95:
                i += 1
            ns.append(i*10)
        return round(sum(ns)/len(ns))
    
    bald10 = error10(bald_bayesian_acc)
    bald5 = error5(bald_bayesian_acc)
    entropy10 = error10(entropy_bayesian_acc)
    entropy5 = error5(entropy_bayesian_acc)
    var_ratios10 = error10(var_ratios_bayesian_acc)
    var_ratios5 = error5(var_ratios_bayesian_acc)
    mean_std10 = error10(mean_std_bayesian_acc)
    mean_std5 = error5(mean_std_bayesian_acc)
    random10 = error10(random_bayesian_acc)
    random5 = error5(random_bayesian_acc)

    print('%err BALD MaxEnt VarRat MeanSTD Random')
    print('10%', bald10, entropy10, var_ratios10, mean_std10, random10)
    print(' 5%', bald5, entropy5, var_ratios5, mean_std5, random5)


analytic_rmse = load_acc('analytic_pred_rmse.txt')
mfvi_rmse = load_acc('mfvi_pred_rmse.txt')


def plot_rmse():
    ys_a = np.asarray(analytic_rmse)
    ys_b = np.asarray(mfvi_rmse)
    x = np.linspace(0, 1000, num=len(ys_a))

    plt.plot(x, ys_a, color='green', label='Analytic')
    plt.plot(x, ys_b, color='magenta', label='MFVI')

    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlim(0, 1000)
    plt.ylim(0, 0.5)
    plt.xticks(np.arange(0, 1001, 100))
    plt.tight_layout()
    plt.legend()
    plt.show()


def plot_rmse_filled():
    ys_a = np.asarray(analytic_rmse)
    ys_b = np.asarray(mfvi_rmse)
    print(ys_a.shape)
    x = np.linspace(0, 1000, num=ys_a.shape[1])

    plt.plot(x, ys_a.mean(axis=0), color='green', label='Analytic')
    plt.fill_between(x, ys_a.min(axis=0), ys_a.max(axis=0), color='green', alpha=0.2)
    plt.plot(x, ys_b.mean(axis=0), color='magenta', label=f'MFVI')
    plt.fill_between(x, ys_b.min(axis=0), ys_b.max(axis=0), color='magenta', alpha=0.2)

    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlim(0, 1000)
    plt.ylim(0, 0.5)
    plt.xticks(np.arange(0, 1001, 100))
    plt.tight_layout()
    plt.legend()
    plt.show()


acquisition_comparison()
acquisition_count()
plot_acc_filled(bald_bayesian_acc, bald_det_acc, 'BALD')
plot_acc_filled(entropy_bayesian_acc, entropy_det_acc, 'Max Entropy')
plot_acc_filled(var_ratios_bayesian_acc, var_ratios_det_acc, 'Var Ratios')
plot_rmse()
plot_acc_novel(bald_bayesian_acc, bald_det_acc, bald_novel_acc, 'BALD')
plot_acc_novel(entropy_bayesian_acc, entropy_det_acc, entropy_novel_acc, 'Max Entropy')
plot_acc_novel(var_ratios_bayesian_acc, var_ratios_det_acc, var_ratios_novel_acc, 'Var Ratios')

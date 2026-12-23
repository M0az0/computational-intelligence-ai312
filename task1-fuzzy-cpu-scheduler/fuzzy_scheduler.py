
import matplotlib.pyplot as plt
import numpy as np
import skfuzzy as fuzz

# 1. Define universes
x1 = np.arange(0, 101, 1)
x2 = np.arange(0, 10.1, 0.1)
y = np.arange(0, 51, 1)

# 2. Membership functions for CPU Burst Time
x1_short = fuzz.trimf(x1, [0, 0, 40])
x1_medium = fuzz.trimf(x1, [20, 50, 80])
x1_long = fuzz.trapmf(x1, [60, 80, 100, 100])

# 3. Membership functions for Process Priority
x2_low = fuzz.trimf(x2, [0, 0, 6])
x2_medium = fuzz.trimf(x2, [0, 5, 10])
x2_high = fuzz.trimf(x2, [0, 10, 10])

# 4. Output membership functions: Time Quantum
y_vs = fuzz.trimf(y, [0, 0, 12.5])
y_s = fuzz.trimf(y, [0, 12.5, 25])
y_m = fuzz.trimf(y, [12.5, 25, 37.5])
y_l = fuzz.trimf(y, [25, 37.5, 50])
y_vl = fuzz.trimf(y, [37.5, 50, 50])

# 5. Crisp input values
burst_val = 25
priority_val = 8

# 6. Fuzzification
mu_short = np.interp(burst_val, x1, x1_short)
mu_medium = np.interp(burst_val, x1, x1_medium)
mu_long = np.interp(burst_val, x1, x1_long)

mu_low = np.interp(priority_val, x2, x2_low)
mu_p_medium = np.interp(priority_val, x2, x2_medium)
mu_high = np.interp(priority_val, x2, x2_high)

# 7. Rule evaluation using MIN
alpha1 = min(mu_short, mu_high)
alpha2 = min(mu_short, mu_low)
alpha3 = min(mu_medium, mu_high)
alpha4 = min(mu_long, mu_high)
alpha5 = min(mu_long, mu_low)

# 8. Mamdani implication
rule1 = np.fmin(y_vl, alpha1)
rule2 = np.fmin(y_m, alpha2)
rule3 = np.fmin(y_l, alpha3)
rule4 = np.fmin(y_m, alpha4)
rule5 = np.fmin(y_vs, alpha5)

# 9. Aggregation using MAX
MF = np.fmax(
    rule1,
    np.fmax(
        rule2,
        np.fmax(
            rule3,
            np.fmax(rule4, rule5)
        )
    )
)

# 10. Defuzzification
COG = fuzz.defuzz(y, MF, 'centroid')
FOM = y[np.argmax(MF)]
LOM = fuzz.defuzz(y, MF, 'lom')
MOM = fuzz.defuzz(y, MF, 'mom')

# 11. Display results
print('COG =', COG)
print('FOM =', FOM)
print('LOM =', LOM)
print('MOM =', MOM)

# 12. Plot results
plt.plot(y, MF, 'k', linewidth=2)

plt.axvline(
    COG,
    color='red',
    linestyle='--',
    label=f'COG = {COG:.2f}'
)

plt.xlabel('Time Quantum (ms)')
plt.ylabel('Membership Degree')
plt.title('Fuzzy CPU Scheduling Defuzzification')
plt.legend()
plt.grid(True)
plt.show()

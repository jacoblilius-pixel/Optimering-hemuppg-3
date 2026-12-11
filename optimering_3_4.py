import numpy as np 
from qpsolvers import Problem, solve_problem
import matplotlib.pyplot as plt
#Problemdata från matlab med rng(001130)
#C och mu till Python

def matris_C():
    """Kovariansmatris C, 8x8"""
    matris = np.array([[4.0000,-2.7582,2.2319,-2.3625,2.6272,-2.4781,2.6113,-2.4050],
              [-2.7582,7.6075,-4.6170,4.3442,-4.5288,4.1011,-4.2014,3.7905],
              [2.2319,-4.6170,11.2083,-7.9095,7.3295,-6.2224,6.1196,-5.3678],
              [-2.3625,4.3442,-7.9095,22.3264,-15.5169,11.7094,-10.7963,9.0912],
              [2.6272,-4.5288,7.3295,-15.5169,43.1372,-24.4143,20.0093,-15.7960],
              [-2.4781,4.1011,-6.2224,11.7094,-24.4143,55.2707,-33.9738,23.8400],
              [2.6113,-4.2014,6.1196,-10.7963,20.0093,-33.9738,83.5320,-43.9619],
              [-2.4050,3.7905,-5.3678,9.0912,-15.7960,23.8400,-43.9619,92.5463],
              ])
    return matris

def vektor_e():
    return np.array([1,1,1,1,1,1,1,1])

def vektor_mu():
    """Förväntade avkastning, mu 8x1"""
    vek_mu = (np.array([3,4,5,6,7,8,9,10]))
    vektor_mu = vek_mu.astype(float)
    return vektor_mu

def linjär_q():
    """Linjärterm saknas i målfunktionen, sätter vektor med 0:or till solvern"""
    q = np.zeros(8)
    return q

def förväntad_avkastning_r():
    vektor_r = np.linspace(3,9,25)
    return vektor_r

C = matris_C()
mu = vektor_mu().reshape(1,8) #Motsvarande A i solvern
e = vektor_e().reshape(1,8)
q = linjär_q()
r = förväntad_avkastning_r() #Motsvarande b i solvern
lb = np.zeros(8)


#Ursprungligt problem
sigma_ursprung = []
mu_x_ursprung_lista = []
A = np.vstack([mu,e])
for värde in r:
    b = np.array([värde,1])
    ursprungsproblem = Problem(C,q,A=A,b=b,lb=lb)
    lösning_ursprung = solve_problem(ursprungsproblem, solver="quadprog")
    x_ursprung = lösning_ursprung.x
    sigma = np.sqrt(x_ursprung.T@C@x_ursprung)
    mu_x_ursprung = mu@x_ursprung
    sigma_ursprung.append(sigma)
    mu_x_ursprung_lista.append(mu_x_ursprung)


#Lösning problem med blankning
lista_x = []
lista_u = []
lista_v = []
lista_sigma_x = []
lista_mu_x = []

for avkastning in r:
    b_1 = np.array([avkastning,1])
    problem = Problem(C,q,A=A,b=b_1,lb=None)
    lösning = solve_problem(problem, solver="quadprog")
    x = lösning.x
    sigma_x = np.sqrt(x.T@C@x)
    u = -lösning.y[0]
    v = lösning.y[1]
    mu_x = mu@x
    lista_u.append(u)
    lista_x.append(x)
    lista_sigma_x.append(sigma_x)
    lista_v.append(v)
    lista_mu_x.append(mu_x)

plt.plot(sigma_ursprung, mu_x_ursprung_lista, color='red', label ="Ursprungliga problemet", marker = "o")
plt.plot(lista_sigma_x, lista_mu_x, color='blue', label ="Modifierat problem med blankning", marker = ".")
plt.xlabel("σ(x)")
plt.ylabel("μ(x)")
plt.legend()
plt.grid()
plt.savefig("Opt 3_uppg4.pdf")
plt.show()
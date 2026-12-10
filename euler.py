import pandas as pd

def model_derivatives(T, V, C, R):

    S0 = 10.0; E0 = 5.0; L = 1.0
    lam = 0.1; eta = 0.1; alpha = 0.1
    beta = 0.1; sigma = 0.1; gamma = 0.1
    delta = 0.01; mu = 0.1

    dT = S0 + L * beta * V - lam * T - eta * R
    dV = E0 + alpha * T - beta * V - sigma * V
    dC = beta * V - delta * T * C - gamma * C
    dR = gamma * C - mu * R
    
    return dT, dV, dC, dR

def euler_method(T0, V0, C0, R0, t0, t_end, h):
    results = []
    t = t0
    T, V, C, R = T0, V0, C0, R0
    
    n = 0
    # الصف الأول (n=0)
    results.append({
        "n": n, "t": round(t, 1), 
        "T": round(T, 3), "V": round(V, 3), 
        "C": round(C, 3), "R": round(R, 3)
    })
    
    while t < t_end - 1e-9:
        dT, dV, dC, dR = model_derivatives(T, V, C, R)
        
        T += h * dT
        V += h * dV
        C += h * dC
        R += h * dR
        t += h
        n += 1
        
        results.append({
            "n": n, "t": round(t, 1), 
            "T": round(T, 6), "V": round(V, 6), 
            "C": round(C, 6), "R": round(R, 6)
        })
        
    return pd.DataFrame(results)

T0, V0, C0, R0 = 20.0, 10.0, 5.0, 0.0
t0, t_end = 0.0, 0.3
h = 0.1

df = euler_method(T0, V0, C0, R0, t0, t_end, h)

print(df.to_string(index=False))

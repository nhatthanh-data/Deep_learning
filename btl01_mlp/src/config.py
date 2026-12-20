"""Cấu hình chung & baseline cho toàn bộ thí nghiệm (một nơi duy nhất để công bố siêu tham số)."""
DATA_SEED = 42          
N_POOL    = 2000        
N_VAL     = 200         
N_TEST    = 100        
N_TEST_BIG = 5000       

BASELINE = dict(
    hidden=[16, 16],    
    activation="tanh",
    optimizer="adam",
    lr=5e-3,
    batch_size=64,
    max_epochs=300,
    patience=50,        
    n_train=1000,
)
SEEDS = [0, 1, 2, 3, 4]          
A_VALUES = list(range(200, 2001, 200))
B_VALUES = list(range(1, 11)) + [16, 32, 64]
C_VALUES = [1, 2, 3, 4, 5, 6]
C_WIDTH  = 16

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.animation import FuncAnimation
from scipy.optimize import root_scalar
from numpy.random import default_rng, SeedSequence

"""
Agent Based Model - each ant moves within a time step until u_e is equal for each foraging site
Assumes omniscience - each ant can see the entire environment at a given time step
Individual-level strategy
Environment -  2-D Torus
Algorithm - computes u_e for each site in each time step, sends ants to most favorable site, re-evaluates foraging environment to be used in next time step

Details:
   Tracks movement of each ant using city block distance
   Calculates total time budget for each site (1/u_e)
   Uses a simple switching rule that does not include a tax on crowding
To do:
   Tweak parameters to more closely match optimization model

"""

## Parameters (from paper)
o = 0.1 ## sigma
b = 1.0
v = 2.5
eta = 1 ## New, seed finding parameter - if eta=1 or R_i is extremely high, prob_find_seed > 1


## Variables 
F = 1890 ## No. of ants in the colony
L = 70   ## size of the landscape (if L=70, cartesian coordinates from -35 to 35)
nest_coord = np.array([0,0]) ## Nest location in cartesian coordinates


## Creating the 2-D Torus Matrix
x = nest_coord[0] ## x-coordinate of nest location
y = nest_coord[1] ## y-coordinate of nest location

x_crds = np.arange(-L//2,L//2 + 1) ## creating cartesian coordinates for x including 0 (+1)
y_crds = np.arange(-L//2,L//2 + 1) ## creating cartesian coordinates for y including 0 (+1)

x_grid, y_grid = np.meshgrid(x_crds,y_crds) ## creating the 2D torus matrix
x_flat = x_grid.flatten()
y_flat = y_grid.flatten()
coords_flat = np.column_stack((x_flat,y_flat))

x_dists = np.minimum(np.abs(x_flat - x), L - np.abs(x_flat - x)) ## Creating distances in the x-direction from nest location to each foraging site
y_dists = np.minimum(np.abs(y_flat - y), L - np.abs(y_flat - y)) ## Creating distances in the y-direction from nest location to each foraging site

dists = x_dists + y_dists  ## In city block distance, the total distance to a site is the x-distance + y-distance
d = dists
n = len(d)                 ## n is the counter for foraging sites, the no. of distances to possible foraging sites = total no. of foraging sites 
sites = np.arange(n)       ## give each foraging site in the torus a number (identifier)

T = dists / v ## calculating travel time 

d_matrix = d.reshape((L+1,L+1))        ## creating a 2D matrix of distances to travel 
T_matrix = T.reshape((L+1,L+1))        ## creating a 2D matrix of travel times 
site_matrix = sites.reshape((L+1,L+1)) ## 2D matrix with of foraging site ID's

nest_idx = np.where(np.all(coords_flat == nest_coord, axis=1))[0][0] ## nest site identifier (int)
nest_site = np.argwhere(site_matrix == nest_idx)[0]                  ## matrix coordinates of nest location

d_ordered = np.column_stack((coords_flat[np.argsort(dists)],dists[np.argsort(dists)])) ## [x-coordinate, y-coordinate, distance from nest] shape=(n, 3)
T_ordered = T[np.argsort(dists)] ## All travel distances ordered, coincides with d_ordered, shape=(n, )

print("n is",n) 


def Teq(d,v):
    """
    calculates travel time
    args:
        d, distance to site
        v, speed of an ant
    returns:
        float, calculated t
    """
    T = d/v
    return T

def feq(o,T,b,p):
    """
    (Equation 4)
    calculates number of foragers assigned to a site
    args:
        o, float, resource renewal rate
        T, float, travel time to site
        b, float, foraging pressure from other agents
        p, float, number of foragers searching in site 
    returns:
        float, calculated f_i
    """
    f = (1 + ((o*T)/(b + p))) * p
    return f

def W_eq(o,p,b):
    """
    (Equation 1)
    calculates total resource collection rate from a site
    args:
        o, float, resource renewal rate
        p, float, number of foragers searching in site
        b, float, foraging pressure from other agents
    returns:
        float, calculated total resource collection rate from a site
    """
    W = o * (p/(b + p))

    return W

def u_eeq(W,f):
    """
    calculates maximum individual-level seed collection rate
    Individual-level strategy 
    args:
        W, float, total resource collection rate from a site 
        f, float, number of foragers assigned to a site
    returns:
        float, calculated u_e value
    """
    u_e = W/f 

    return u_e

def peq(o,u_e,T,b):
    """
    (Equation 6)
    Individual-level strategy
    calculates number of foragers searching in a site
    args:
        o, float, resource renewal rate
        u_e, float, maximum seed collection rate for individual-level strategy
        T, float, travel time to site
        b, float, foraging pressure from other agents
    returns:
        float, calculated peq value
    """
    p = o * ((1/u_e) - T) - b
    if p < 1e-12:
        return 0
    else:
        return p

def R_eq(o,eta,b,p):
    """
    Number of seeds in a foraging site
    args:
        o, float, resource renewal rate
        b, float, foraging pressure from other agents
        p, float, number of foragers searching in foraging site
    returns:
        float, number of seeds in foraging site
    """

    R_i = o/(eta*(b + p))

    return R_i

def time_eq(T,o,b,p):
    """
    calculates search time per ant
    args:
        T, float, travel time to site
        o, float, resource renewal rate
        b, float, foraging pressure from other agents
        p, float, number of foragers searching in site
    returns: 
        float, fraction of time spent searching  
    """

    st = (1/T)/((1/T)+(o/(b+p)))    ## calculates search time
    tot_time = st + (2*T)           ## calculates total time

    return st, tot_time

def sigmoid_probs(T):
    """
    Uses T-values sent in, and returns normalized probability of visiting a site
    args:
        T, float, travel time to site
    returns:
        array, normalized probabilities, sum is a float
    """
    
    sensitivity = -0.35
    infl_pt = T.max() / 2

    sigmoid = 1 / (1 + np.exp(-sensitivity * (T - infl_pt)))

    normalized_values = sigmoid / np.sum(sigmoid) ## dim: (n,)

    return normalized_values

def diff_sigmoid_probs(diff_T):
    """
    Returns normalized sigmoid-based probabilities of switching sites
    args:
        diff_T, float, difference in time it takes to get a seed
    returns:
        array, normalized probabilities, sum is a float
    """

    sensitivity = 0.05
    infl_pt = 10

    sigmoid = 1 / (1 + np.exp(-sensitivity * (diff_T - infl_pt)))

    return sigmoid

def make_next_step(x_pos,y_pos,target_x,target_y):
    """
    Calculates the next step an ant will take
    args:
        x, int, "pos" matrix coord (row)
        y, int, "pos" matrix coord (col)
        dx, int, target site matrix coord (row)
        dy, int, target site matrix coord (col)
    returns:
        array, [nx, ny]
        nx, float, next step matrix coord (row)
        ny, float, next step matrix coord (col)
    """

    ## distance to target site
    dx = ((target_x - x_pos + (L+1)/2) % (L+1)) - (L+1)/2
    dy = ((target_y - y_pos + (L+1)/2) % (L+1)) - (L+1)/2

    ## City block distance movement
    if abs(dx) > abs(dy):
        nx = x_pos + int(np.sign(dx))
        ny = y_pos

    elif abs(dx) < abs(dy):
        nx = x_pos 
        ny = y_pos + int(np.sign(dy))
    
    else: 
        if np.random.rand() < 0.5:
            nx = x_pos + int(np.sign(dx))
            ny = y_pos
        else:
            nx = x_pos 
            ny = y_pos + int(np.sign(dy))

    return np.array([nx, ny], dtype=float) 

def find_theta(x_pos, y_pos, target_x, target_y):
    """
    Direction that an ant is traveling
    Not currently used, but may be of interest down the road
    """

    dx = target_y - y_pos
    dy = x_pos - target_x

    theta = np.arctan2(dy, dx)

    return theta

def cart_to_matrix(x, y, L):
    """
    Take cartesian coordinates and converts to matrix index
    """
    mid = (L+1) // 2
    row = int(mid - y) % (L+1)
    col = int(mid + x) % (L+1)
    return row, col

def index_to_cart(row, col, L):
    """
    Take matrix index and convert it to cartesian coordinates
    """
    mid = (L+1) // 2
    x = col - mid 
    y = mid - row
    return x, y

def run_simulation(timesteps, rng):
    """
    Runs the actual simulation, calling the above parameters, variables, and equations
    """

    ## initial conditions (n, n)
    p_i = np.zeros((L+1,L+1), dtype=float) 
    f_i = np.zeros((L+1,L+1), dtype=float)
    R_i = np.full((L+1,L+1), o/(eta*b)) 
    W_i = np.zeros((L+1,L+1), dtype=float)
    ue_i = np.zeros((L+1,L+1), dtype=float) ## current u_e values for each time step, overwritten 

    ## Initialize ants, initial state is that all ants are at the colony
    """
    List of dictionaries, each dictionary represents one ant
    args:
        "state": "colony", "to_site", "searching", "returning" 
        "site": which site the ant is assigned to (site index, not coordinate)
        "site_coords": tuple coordinates of the assigned site 
        "pos": list of tuple coordinate position at time step t
        "target_site": tuple coordinate of where the ant is moving towards
        "direction": arctan angle from nest <--> target_site, not currently used, but may be of interest down the road
        "next_step": array [nx, ny], location where the ant will go next
        "time_spent": cumulative time spent outside of nest
        "search_time": how long it takes to find a seed at assigned site
        "colony_seeds": how many seeds brought back 
    """
    ants = [{"state": "colony", 
            "site": None,
            "site_coords": float, 
            "pos": float, 
            "target_site": float, 
            "direction": float, ## not currently used, but may be of interest down the road
            "next_step": None,
            "time_spent": 0, 
            "search_time":0,
            "colony_seeds":0} 
            for _ in range(F)]


    ## Time step for ABM
    dt = 0.4 ## time it takes to travel 1m

    ## Preparing to save data, 3D Matrixes
    Ws = np.zeros((L+1,L+1,time_steps))
    fs = np.zeros((L+1,L+1,time_steps))
    ps = np.zeros((L+1,L+1,time_steps))
    ues = np.zeros((L+1,L+1,time_steps))
    Rs = np.zeros((L+1,L+1,time_steps))   ## seeds

    ant_positions = np.zeros((F, time_steps, 2), dtype=float)

    ant_time_steps_site = []
    ant_time_steps_total = []

    seeds_from_sites = np.zeros((L+1,L+1),dtype=float) ## how many seeds are collected from each foraging site
    colony_seeds = 0 ## How many seeds total are brought back to the colony

    initial_probs = sigmoid_probs(T_matrix) ## initial probability of being assigned to a given foraging site

    for ant in ants:
        """
        Updating each ant's individual dictionary:
           Choosing an initial site to visit, still located in the colony
              Site choice uses the site index, not the coordinate
        """
        site_choice = rng.choice(n,p=initial_probs.flatten())  
        ant["site"] = site_choice
        ant["state"] = "to_site"
        ant["pos"] = nest_site 

        site_choice_coord = np.where(site_matrix == site_choice)
        target_site_x = site_choice_coord[0][0]
        target_site_y = site_choice_coord[1][0]

        ant["site_coords"] = np.array([target_site_x, target_site_y], dtype=int)
        ant["target_site"] = np.array([target_site_x, target_site_y], dtype=int)

        ant["next_step"] = make_next_step(ant["pos"][0], ant["pos"][1], ant["target_site"][0], ant["target_site"][1]) ## where the ant will go next

        ant["direction"] = find_theta(ant["pos"][0], ant["pos"][1], ant["target_site"][0], ant["target_site"][1])

        ant["time_spent"] = 0
        ant["search_time"] = 0
        f_i[ant["site_coords"][0], ant["site_coords"][1]] += 1 ## NOTE: Is there a mismatch of indexes here? 

    ## Graph showing initial allocation of ants

    # plt.figure(figsize=(6,6))
    # plt.title("Ant Territory Density: Colony 0")
    # plt.xlabel("x-coordinate")
    # plt.ylabel("y-coordinate")

    # # imshow: origin='lower' so (0,0) is bottom-left
    # plt.imshow(f_i, cmap='Greens', origin='lower')

    # # Ticks matching torus coordinates
    # tick_positions = np.arange(0, L+1, 5)
    # tick_labels = np.arange(-L//2, L//2 + 1, 5)
    # plt.xticks(tick_positions, tick_labels)
    # plt.yticks(tick_positions, tick_labels)
    # plt.colorbar(label="Number of ants (fs)")
    # plt.show()

    # exit()

    for t in range(time_steps):
        """
        Algorithm:
           Every ant starts in state "to_site"
           Calculates global environment for each time step
           Updates every ant for every time step
           Ants are traveling, searching, returning, or switching sites
           Re-evaluates global environment (u_e, f_i, p_i, W_i, seeds)
           Stops after t time_steps
        """

        for i in range(L+1):
            for j in range(L+1):
                """
                Calculate conditions at all foraging sites at each time step
                """
                 
                R_i[i,j] += R_eq(o,eta,b,p_i[i,j]) ## Seed renewal

                W_i[i,j] = W_eq(o,p_i[i,j],b) ## Current conditions

                if f_i[i,j] == 0:
                    ue_i[i,j] = 0
                else:
                    ue_i[i,j] = u_eeq(W_i[i,j],f_i[i,j]) ## initially chances of going to a site are equal
                
        
        for ant in ants:
            if ant["state"] == "to_site":
                """
                Walking to the site
                If you reach the site, search for a seed
                """
        
                ant["pos"] = ant["next_step"][0], ant["next_step"][1] ## updating ant position

                ant["next_step"] = make_next_step(ant["pos"][0], ant["pos"][1], ant["target_site"][0], ant["target_site"][1]) ## calculating next location the ant will go
                ant["direction"] = find_theta(ant["pos"][0], ant["pos"][1], ant["target_site"][0], ant["target_site"][1]) ## direction ant is heading
                
                ant["time_spent"] += 1

                if np.array_equal(ant["pos"], ant["site_coords"]):
                    """
                    Ant has arrived at its assigned foraging site
                    Update status to searching
                    """
                    
                    ant["state"] = "searching"
                    ant["next_step"] = None
                    p_i[ant["site_coords"][0],ant["site_coords"][1]] += 1

            elif ant["state"] == "searching":
                """
                Ant is searching at foraging site
                """

                ant["time_spent"] += 1   ## unit: time steps
                ant["search_time"] += 1  ## unit: time steps 

                if R_i[ant["site_coords"][0], ant["site_coords"][1]] < 1:
                    """
                    If there are no seeds, prob(finding seed) = 0
                    Wait for seeds to appear
                    """
                    continue

                if R_i[ant["site_coords"][0], ant["site_coords"][1]] >= 1:
                    """
                    If there are seeds at the foraging site, look for a seed
                    """
                    
                    prob_find_seed = 1 - np.exp(-eta * R_i[ant["site_coords"][0], ant["site_coords"][1]])
                    found_seed = rng.random() < prob_find_seed
                
                    if found_seed == True:
                        """
                        If you have found a seed
                        Return to the nest
                        """
                        
                        ant["state"] = "returning" 

                        p_i[ant["site_coords"][0], ant["site_coords"][1]] -= 1
                        R_i[ant["site_coords"][0], ant["site_coords"][1]] -= 1

                        ant["target_site"] = nest_site

                        ant["direction"] = find_theta(ant["pos"][0], ant["pos"][1], ant["target_site"][0], ant["target_site"][1])
                        
                        ant["next_step"] = make_next_step(ant["pos"][0], ant["pos"][1], ant["target_site"][0], ant["target_site"][1])
                    
            elif ant["state"] == "returning":
                """
                Ant is returning to the nest with a seed
                """
                
                ant["pos"] = ant["next_step"][0], ant["next_step"][1]

                ant["next_step"] = make_next_step(ant["pos"][0], ant["pos"][1], nest_site[0], nest_site[1])

                ant["direction"] = find_theta(ant["pos"][0], ant["pos"][1], nest_site[0], nest_site[1])

                ant["time_spent"] += 1

                if np.array_equal(ant["pos"], ant["target_site"]):
                    """
                    Ant has arrived back at the colony
                    Choose new site (pick a foraging site location thta is not the nest, weight each site to have p-ants so that other ants can 'see' that site)
                    """
                    
                    ant["state"] = "colony"
                    
                    ant_time_steps_site.append(ant["site"])
                    ant_time_steps_total.append(ant["time_spent"])

                    f_i[ant["site_coords"][0], ant["site_coords"][1]] -= 1
                    seeds_from_sites[ant["site_coords"][0], ant["site_coords"][1]] += 1
                    colony_seeds += 1


                    ## Choosing a new foraging site
                    epsilon = 50 ## New, parameter, weight for vacant sites, epsilon between 0-100

                    good_mask = ((site_matrix != ant["site"]) & (site_matrix != nest_idx)).flatten() ## Which sites are valid to pick from (not the nest)

                    weighted_sites = (p_i + epsilon).flatten() ## Adding p ants to each site, and finding which of those sites are valid
                    valid_sites = np.where(good_mask)[0]       ## indices of valid sites (not coords)
                    
                    weighted_ants = weighted_sites[valid_sites]  ## valid sites with weighted ants (in no. of p ants)

                    ## Which site you randomly pick is based on the number of p ants there (weighted and normalized probabilities)
                    possible_sites_probs = weighted_ants / (np.sum(weighted_ants)) ## NOTE: ALL PROBS THE SAME IF 0 P ANTS IN ALL SITES

                    new_site = rng.choice(valid_sites,p=possible_sites_probs) ## selecting a new site

                    ## Comparing how long it took you to find a seed (actual_time) with how long it will take you to find the next seed at any of the possible foraging sites
                    actual_time = ant["time_spent"]
                    all_sites = np.arange(0,(L+1)**2)
                    expected_time = ((2 * T[all_sites]) + (1/prob_find_seed)) / dt
                    diff_Ts = actual_time - expected_time ## difference in times between how long it took you to get your previous seed and how long it will take you to get any other seed

                    ## The difference in time of getting a seed at your new prospective foraging site compared to your previous foraging site
                    diff_T = diff_Ts[new_site]

                    ## Probability of switching to your new prospective foraging site is based off of this time difference (diff_Ts, normalized)
                    switch_prob = diff_sigmoid_probs(diff_T)

                    prev_site = ant["site"] ## log of your previous foraging site, if ant does not switch to new foraging site
                    prev_coord = ant["site_coords"]

                    if rng.random() < switch_prob:
                        """
                        If the ant picks to visit the new foraging site (switches sites)
                        """
                        ant["site"] = new_site

                        site_choice_coord = np.where(site_matrix == new_site)

                        ant["site_coords"] = np.array([site_choice_coord[0][0], site_choice_coord[1][0]], dtype=int)
                        ant["target_site"] = np.array([site_choice_coord[0][0], site_choice_coord[1][0]])

                        ant["next_step"] = make_next_step(ant["pos"][0], ant["pos"][1], ant["target_site"][0], ant["target_site"][1])
                        ant["direction"] = find_theta(ant["pos"][0], ant["pos"][1], ant["target_site"][0], ant["target_site"][1])

                        f_i[ant["site_coords"][0], ant["site_coords"][1]] += 1
                        ant["state"] = "to_site" 

                    else:
                        """
                        If the ant chooses to visit its previous foraging site (no site switch)
                        """
                        ant["site"] = prev_site ## NOTE: These may be redundant given that they're never overwritten
                        ant["site_coords"] = prev_coord
                        ant["target_site"] = prev_coord
                        ant["next_step"] = make_next_step(ant["pos"][0], ant["pos"][1], ant["target_site"][0], ant["target_site"][1])
                        ant["direction"] = find_theta(ant["pos"][0], ant["pos"][1], ant["target_site"][0], ant["target_site"][1])
                        f_i[ant["site_coords"][0], ant["site_coords"][1]] += 1
                        ant["state"] = "to_site"
                    
                    ## reset time_spent and search_time
                    ant["time_spent"] = 0
                    ant["search_time"] = 0

        ## saving the data from this iteration
        Ws[:,:,t] = W_i
        fs[:,:,t] = f_i
        ps[:,:,t] = p_i 
        ues[:,:,t] = ue_i
        Rs[:,:,t] = R_i
        
        for ant_idx, ant in enumerate(ants):
            ant_positions[ant_idx, t, :] = ant["pos"]

        if t == time_steps - 1:
            print(f"ran out of time steps at t{t}") ## shows when iteration is done
    
    return Ws, fs, ps, ues, Rs, ant_positions, seeds_from_sites, colony_seeds, ant_time_steps_site, ant_time_steps_total


## Running the simulation, averages over many trials
time_steps = 2000 
trials = 20
# Ws, fs, ps, ues, Rs, ant_positions, seeds_from_sites, colony_seeds = run_simulation()

## Ensures that each trial is different (different random seeds)
# rngs = [np.random.default_rng(seed=i) for i in range(trials)]
master_ss = SeedSequence()
child_seeds = master_ss.spawn(trials)
rngs=[default_rng(s) for s in child_seeds]

## Saves the results in a mega-list
results_list = [run_simulation(timesteps=time_steps, rng=rngs[i]) for i in range(trials)] ## list, len(results_list) = no. of trials, len(results_list[0]) = no. of matrices returned, len(results_list[1]) = L+1

## List of arrays for each trial (extracted from the mega-list)
trial_Ws = [results_list[i][0] for i in range(len(results_list))] ## All Ws 
trial_fs = [results_list[i][1] for i in range(len(results_list))]
trial_ps = [results_list[i][2] for i in range(len(results_list))]
trial_ues = [results_list[i][3] for i in range(len(results_list))]
trial_Rs = [results_list[i][4] for i in range(len(results_list))]
trial_ant_positions = [results_list[i][5] for i in range(len(results_list))]
trial_seeds_from_sites = [results_list[i][6] for i in range(len(results_list))]
trial_colony_seeds = [results_list[i][7] for i in range(len(results_list))]
ant_time_steps_site = np.array([results_list[i][8] for i in range(len(results_list))][0])
ant_time_steps_total = np.array([results_list[i][9] for i in range(len(results_list))][0])

ant_time_steps_unordered = np.column_stack((ant_time_steps_site,ant_time_steps_total))
ant_time_steps_ordered = ant_time_steps_unordered[np.argsort(ant_time_steps_site)]


## Averages from all trials (L, L, time_steps)
Ws_ave = np.mean(np.stack(trial_Ws, axis=0), axis=0)
fs_ave = np.mean(np.stack(trial_fs, axis=0), axis=0)
ps_ave = np.mean(np.stack(trial_ps, axis=0), axis=0)
ues_ave = np.mean(np.stack(trial_ues, axis=0), axis=0)
Rs_ave = np.mean(np.stack(trial_Rs, axis=0), axis=0)
seeds_ave = np.mean(np.stack(trial_seeds_from_sites, axis=0), axis=0)

exit() ## so the program doesn't immediately show all graphs



## === Graphs === 
## NOTE: if you run Python from the console using python -i .\filename.py, you can paste these lines of code into the console and produce your graphs



## === Graphing p vs. f ants ===
plt.figure()
d_test = d_matrix.flatten()
f_test = fs_ave[:,:,time_steps-1].flatten() ## average over 50 trials, last time step
# f_filtered = f_test > 0.4
p_test = ps_ave[:,:,time_steps-1].flatten()
plt.title(f"p & f ants vs. distance, L={L}, n={trials}")
plt.xlabel("Distance to foraging site (m)")
plt.ylabel("No. of ants")
plt.scatter(d_test, f_test, label="f_i", c='#785ef0')
# plt.scatter(d_test, f_filtered, label='filtered f')
plt.scatter(d_test, p_test, label="p_i", c='#ffb000')
# coeffs = np.polyfit(d_test, f_filtered, 2)
# f_fit = np.polyval(coeffs, d_test)
# plt.plot(d_test, f_fit, color='red', label='Line of best fit')
plt.legend()
plt.show()




## === Graphing visitation of a single site over time ===
graph_times = np.array(range(0,time_steps,1))
site = [25,27]
plt.figure()
plt.title("Number of ants at a single site over time")
plt.xlabel("Time (dt)")
plt.ylabel("No. of ants")
plt.scatter(graph_times,ps_ave[site[0], site[1], :], label="p ants")
plt.scatter(graph_times,fs_ave[site[0], site[1], :], label = "f ants")
# plt.plot(graph_times,Ws[site], label = "Ws")
# plt.plot(graph_times, Rs[site], label="Rs")
# plt.plot(graph_times,ues[site], label="ues")
plt.legend()
plt.show()




## === 2D Graphs === 
plt.figure(figsize=(6,6))
plt.title("Ant Territory Density: Colony 0")
plt.xlabel("x-coordinate")
plt.ylabel("y-coordinate")

# colors = ['#ffffff','#ffb000','#fe6100','#dc267f','#785ef0','#003A54'] ## least to greatest
# colors = ['#003A54']
# custom_cmap = mcolors.ListedColormap(colors)

# plt.imshow(np.sum(fs_ave, axis=2)/time_steps, cmap='Greens', origin='lower') ## average over ALL time steps
plt.imshow(fs_ave[:,:,time_steps-1], cmap='plasma', origin='lower') ## average over all trials for the last time step

# Ticks matching torus coordinates
tick_positions = np.arange(0, L+1, 5)
tick_labels = np.arange(-L//2, L//2 + 1, 5)
plt.xticks(tick_positions, tick_labels)
plt.yticks(tick_positions, tick_labels)
plt.colorbar(label="Number of ants (fs)")
plt.show()




## === Graph of the sigmoid switching rule ===
x_graph = np.arange(-1,2,0.001)
s = 5
y_graph = 1 / (1 + np.exp((s*x_graph) - s/2))
plt.figure()
plt.plot(x_graph,y_graph, color='#fe6100')
plt.axvline(x=0, color='black', linewidth=0.5, linestyle='--', alpha=0.7)
plt.axhline(y=0, color='black', linewidth=0.5, linestyle='--', alpha=0.7)
plt.xlim(-0.5,1.5)
plt.show()



  
## === Position Graph of one ant over time === 
ant_id = 700  # example ant
x_traj = trial_ant_positions[0][ant_id, :, 0]
y_traj = trial_ant_positions[0][ant_id, :, 1]

tick_positions = np.arange(0, L+1, 5)
tick_labels = np.arange(-L//2, L//2 + 1, 5)

plt.figure(figsize=(6,6))
plt.plot(x_traj, y_traj, '-o', markersize=2, alpha=0.7)
plt.title(f"Trajectory of Ant {ant_id}")
plt.xlabel("x-coordinate")
plt.ylabel("y-coordinate")
plt.xticks(tick_positions, tick_labels)
plt.yticks(tick_positions, tick_labels)
plt.xlim(0,50)
plt.ylim(0,50)
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()




## === Animations ===

tick_positions = np.arange(0, L+1, 5)
tick_labels = np.arange(-L//2, L//2 + 1, 5)

#================

data_to_plot_p = ps_ave

fig, ax = plt.subplots(figsize=(6,6))

## initial plot
im = ax.imshow(data_to_plot_p[:,:,0], cmap = "viridis", origin='lower', vmin=0, vmax=np.max(data_to_plot_p))
cbar = fig.colorbar(im)
cbar.set_label("Number of ants")

ax.set_title("Average p ant allocation over time, n=50")
ax.set_xlabel("x-coordinate")
ax.set_ylabel("y-coordinate")
ax.set_xticks(tick_positions, tick_labels)
ax.set_yticks(tick_positions, tick_labels)

def update(frame):
    im.set_data(data_to_plot_p[:,:,frame])
    ax.set_title(f"ps: Time step {frame}")
    return [im]

anim = FuncAnimation(fig, update, frames=1000, interval = 50, blit = True)

anim.save(f"ant_allocation_ps.gif", writer="imagemagick", fps=30)


#==============


data_to_plot_f = fs_ave

fig, ax = plt.subplots(figsize=(6,6))

## initial plot
im = ax.imshow(data_to_plot_f[:,:,0], cmap = "viridis", origin='lower', vmin=0, vmax=np.max(data_to_plot_f))
cbar = fig.colorbar(im)
cbar.set_label("Number of ants")

ax.set_title("f ant allocation over time")
ax.set_xlabel("x-coordinate")
ax.set_ylabel("y-coordinate") 
ax.set_xticks(tick_positions, tick_labels)
ax.set_yticks(tick_positions, tick_labels)  

def update(frame):
    im.set_data(data_to_plot_f[:,:,frame])
    ax.set_title(f"fs: Time step {frame}")
    return [im]

anim = FuncAnimation(fig, update, frames=time_steps, interval = 50, blit = True)

anim.save(f"ant_allocation_fs.gif", writer="imagemagick", fps=30)


#==========


data_to_plot_R = Rs_ave

fig, ax = plt.subplots(figsize=(6,6))

## initial plot
im = ax.imshow(data_to_plot_R[:,:,0], cmap = "viridis", origin='lower', vmin=0, vmax=np.max(data_to_plot_R))
cbar = fig.colorbar(im)
cbar.set_label("Seeds per site")

ax.set_title("Seeds per site over time")
ax.set_xlabel("x-coordinate")
ax.set_ylabel("y-coordinate") 
ax.set_xticks(tick_positions, tick_labels)
ax.set_yticks(tick_positions, tick_labels)  

def update(frame):
    im.set_data(data_to_plot_R[:,:,frame])
    ax.set_title(f"Seeds: Time step {frame}")
    return [im]

anim = FuncAnimation(fig, update, frames=1000, interval = 50, blit = True)

anim.save(f"ant_allocation_Rs.gif", writer="imagemagick", fps=30)


#==========

data_to_plot_W = Ws_ave

fig, ax = plt.subplots(figsize=(6,6))

## initial plot
im = ax.imshow(data_to_plot_W[:,:,0], cmap = "viridis", origin='lower', vmin=0, vmax=np.max(data_to_plot_W))
cbar = fig.colorbar(im)
cbar.set_label("Seed collection rate per site")

ax.set_title("Seed collection rate per site over time")
ax.set_xlabel("x-coordinate")
ax.set_ylabel("y-coordinate") 
ax.set_xticks(tick_positions, tick_labels)
ax.set_yticks(tick_positions, tick_labels)  

def update(frame):
    im.set_data(data_to_plot_W[:,:,frame])
    ax.set_title(f"Seed/min: Time step {frame}")
    return [im]

anim = FuncAnimation(fig, update, frames=1000, interval = 50, blit = True)

anim.save(f"ant_allocation_Ws.gif", writer="imagemagick", fps=30)


#==============


data_to_plot_u = ues_ave

fig, ax = plt.subplots(figsize=(6,6))

## initial plot
im = ax.imshow(data_to_plot_u[:,:,0], cmap = "viridis", origin='lower', vmin=0, vmax=np.max(data_to_plot_u))
cbar = fig.colorbar(im)
cbar.set_label("Seed collection rate per ant (u_e) per site")

ax.set_title("Seed collection rate per site per ant (u_e) over time")
ax.set_xlabel("x-coordinate")
ax.set_ylabel("y-coordinate") 
ax.set_xticks(tick_positions, tick_labels)
ax.set_yticks(tick_positions, tick_labels)  

def update(frame):
    im.set_data(data_to_plot_u[:,:,frame])
    ax.set_title(f"Seed/min/ant: Time step {frame}")
    return [im]

anim = FuncAnimation(fig, update, frames=1000, interval = 50, blit = True)

anim.save(f"ant_allocation_ues.gif", writer="imagemagick", fps=30)





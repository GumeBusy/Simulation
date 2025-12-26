%% MA-Enhanced Multiuser Communication Simulation
% Author: Senior Comm. Algorithm Engineer (Gemini Persona)
% Reference: Zhu et al., "Movable-Antenna Enhanced Multiuser Communication via Antenna Position Optimization"
%
% Description: 
% This script reproduces the convergence behavior (Fig. 3) and Signal/Interference power trends (Fig. 4).
% Note: The paper averages over 1000 realizations. This script runs a single realization 
% or a small number to demonstrate functionality quickly.

clear; clc; close all;

%% ================== 1. System Parameters (Table 1) ==================
sys_param.N1 = 4;%number of h
sys_param.N2 = 4;
sys_param.N = sys_param.N1 * sys_param.N2; % Total BS antennas (16)
sys_param.K = 12; % Number of users
sys_param.L = 10;  % Paths per user
sys_param.lambda = 0.01; % Carrier wavelength (m) -> 30GHz
sys_param.J_scale = 2; % Moving region size J = 2 * lambda
sys_param.J = sys_param.J_scale * sys_param.lambda; 
sys_param.r_min = 3; % Min rate (bps/Hz)
sys_param.eta = 2^(sys_param.r_min) - 1; % SINR threshold (linear)
sys_param.sigma2_dBm = -80; 
sys_param.sigma2 = 10^((sys_param.sigma2_dBm-30)/10); % Noise power (Watts)

% Algorithm Hyperparameters
algo_param.T_max = 200; % Max iterations (Paper uses 200, 100 is enough for demo)
algo_param.epsilon = 1e-6; % Convergence threshold
algo_param.tau_init = 0.1 * sys_param.lambda; % Initial step size (approx)
algo_param.kappa = 0.5; % Backtracking scaling
algo_param.xi = 0.6; % Backtracking control
algo_param.delta = 1e-5 * sys_param.lambda; % Finite difference step

% Moving Region Constraints (Centered at 0)
sys_param.region_min = -sys_param.J/2;
sys_param.region_max = sys_param.J/2;

fprintf('Initializing System with N=%d, K=%d, L=%d...\n', sys_param.N, sys_param.K, sys_param.L);

%% ================== 2. Channel Realization ==================
% Generate random channel parameters (AoDs, AoAs, PRMs)
channel_info = generate_channel_params(sys_param);

%% ================== 3. Run Algorithms ==================

% --- Run Algorithm 1: ZF-Based MDD ---
fprintf('Running Algorithm 1 (ZF-Based)...\n');
[power_ZF_history, u_ZF_opt] = run_algo1_ZF(sys_param, algo_param, channel_info);

% --- Run Algorithm 2: MMSE-Based MDD ---
fprintf('Running Algorithm 2 (MMSE-Based)...\n');
[power_MMSE_history, sig_pwr_norm, int_pwr_norm, u_MMSE_opt] = run_algo2_MMSE(sys_param, algo_param, channel_info);

%% ================== 4. Plotting Results ==================

% Fig 3: Convergence of Total Transmit Power
figure(1);
% Convert to dBm
plot(1:length(power_ZF_history), 10*log10(power_ZF_history)+30, 'r--', 'LineWidth', 2); hold on;
plot(1:length(power_MMSE_history), 10*log10(power_MMSE_history)+30, 'b-', 'LineWidth', 2);
xlabel('Iteration Index');
ylabel('Total Transmit Power (dBm)');
legend('Proposed MA-ZF', 'Proposed MA-MMSE');
title('Fig 3: Convergence of Algorithms');
grid on;

% Fig 4: Signal and Interference Power (Normalized) - MMSE only
figure(2);
plot(1:length(sig_pwr_norm), 10*log10(sig_pwr_norm), 'm-.', 'LineWidth', 2); hold on;
plot(1:length(int_pwr_norm), 10*log10(int_pwr_norm), 'g:', 'LineWidth', 2);
xlabel('Iteration Index');
ylabel('Normalized Power (dB)');
legend('Target Signal (MMSE)', 'Interference (MMSE)');
title('Fig 4: Signal vs Interference Power Evolution');
grid on;

fprintf('Simulation Completed.\n');


%% ========================================================================
%%                       LOCAL FUNCTION DEFINITIONS
%% ========================================================================

%% ---------------- Algorithm 1: ZF-Based MDD ----------------
function [p_hist, u_curr] = run_algo1_ZF(sys, alg, chan)
    % Initialize Position (all zeros)
    u_curr = zeros(3 * sys.K, 1); 
    
    % Initial Objective Value
    g_prev = obj_ZF(u_curr, sys, chan);
    p_hist = g_prev;
    
    % Momentum init
    q_mom = zeros(size(u_curr));
    beta = 0.9;
    
    for t = 1:alg.T_max
        % 1. Calculate Gradient (Finite Difference)
        grad = calc_gradient(@(u) obj_ZF(u, sys, chan), u_curr, alg.delta);
        
        % 2. Construct Descent Directions (Simplified MDD: Grad & Momentum)
        % Note: Full BFGS is omitted for stability in this demo script, 
        % but Momentum + Gradient covers the main concept.
        
        % Direction 1: Negative Gradient
        d1 = -grad;
        % Direction 2: Momentum
        q_mom = beta * q_mom + (1-beta) * grad;
        d2 = -q_mom;
        
        candidates = [d1, d2]; 
        
        % 3. Backtracking Line Search for Best Candidate
        best_u = u_curr;
        best_g = g_prev;
        updated = false;
        
        for m = 1:size(candidates, 2)
            d = candidates(:, m);
            norm_d = norm(d);
            if norm_d < 1e-10, continue; end
            d = d / norm_d; % Normalize direction
            
            tau = alg.tau_init;
            grad_des = abs(grad' * d);

            % Line search loop
            for iter_ls = 1:20
                u_try = project_position(u_curr + tau * d, sys);
                g_try = obj_ZF(u_try, sys, chan);
                
                required_des = alg.xi * tau * grad_des;
                % Armijo-like condition (Simplified: Just check descent)
                if g_try < g_prev - required_des
                    if g_try < best_g
                        best_g = g_try;
                        best_u = u_try;
                        updated = true;
                    end
                    break; % Found a valid step for this direction
                else
                    tau = tau * alg.kappa; % Shrink step
                end
            end
        end
        
        % 4. Update
        if ~updated
            % If no improvement, try shrinking step on gradient
            % or terminate if step is too small
             break;
        end
        
        u_curr = best_u;
        p_hist = [p_hist; best_g];
        
        % Convergence Check
        if abs(best_g - g_prev) < alg.epsilon
            break;
        end
        g_prev = best_g;
    end
end

% Objective Function for ZF: Eq (10)
function val = obj_ZF(u_vec, sys, chan)
    H = get_H_matrix(u_vec, sys, chan);
    % Check invertibility (regularize slightly for stability)
    Gram = H' * H;

    % Eq (10): sum( 1 ./ lambda( inv(Omega) * H'H ) )
    % Equivalent to trace( inv(H'H) * Omega )
    % Omega is diag(eta * sigma^2)
    
    try
        InvGram = inv(Gram + 1e-12 * eye(sys.K)); % Add jitter for stability
        Omega_diag = sys.eta * sys.sigma2;
        val = trace(InvGram) * Omega_diag;
    catch
        val = 1e10; % Penalty for singular matrix
    end
end


%% ---------------- Algorithm 2: MMSE-Based MDD ----------------
function [p_hist, sig_hist, int_hist, u_curr] = run_algo2_MMSE(sys, alg, chan)
    % Initialize Position
    u_curr = zeros(3 * sys.K, 1);
    
    % === [CORRECTION] Step 1: Initialize P using ZF solution (Eq 9) ===
    % Reference: Algorithm 2, Line 1 in the paper
    H_init = get_H_matrix(u_curr, sys, chan);
    % Calculate ZF Combiner Norms directly from inv(H'*H)
    try
        invGram = inv(H_init' * H_init + 1e-10 * eye(sys.K)); % Regularize for stability
        %Gram = H_init' * H_init + 1e-10 * eye(sys.K);
        p_vec = zeros(sys.K, 1);
        for k = 1:sys.K
            % Power = ||w_zf_k||^2 * target_snr * noise
            % ||w_zf_k||^2 is the k-th diagonal of inv(H'H)
            p_vec(k) = real(invGram(k,k)) * sys.eta * sys.sigma2;
            %p_vec(k) = norm(H_init\Gram, 2).^2 * sys.eta * sys.sigma2;
        end
    catch
        % Fallback if H is singular at u=0
        p_vec = ones(sys.K, 1) * 0.1; 
    end
    P_curr = diag(p_vec);
    
    % Initial Objective (Total Power)
    f_prev = sum(p_vec);
    p_hist = [f_prev];
    
    % Metrics for Fig 4
    % Need to calculate initial W_MMSE based on this P to get metrics
    W_init = (H_init * P_curr * H_init' + sys.sigma2 * eye(sys.N)) \ H_init;
    [sig_norm, int_norm] = calc_metrics(H_init, W_init, p_vec, sys);
    sig_hist = [sig_norm];
    int_hist = [int_norm];
    
    % MDD Init
    q_mom = zeros(size(u_curr));
    beta = 0.9;
    
    % === Main Loop ===
    for t = 1:alg.T_max
        % 1. Calculate Gradient
        grad = calc_gradient(@(u) obj_MMSE_fixed_P(u, P_curr, sys, chan), u_curr, alg.delta);
        
        % 2. Descent Directions
        d1 = -grad;
        q_mom = beta * q_mom + (1-beta) * grad;
        d2 = -q_mom;
        candidates = [d1, d2];
        
        % 3. Line Search
        best_u = u_curr;
        best_f = f_prev;
        updated_pos = false;
        
        for m = 1:size(candidates, 2)
            d = candidates(:, m);
            if norm(d) < 1e-10, continue; end
            d = d / norm(d);
            
            tau = alg.tau_init;
            for iter_ls = 1:10
                u_try = project_position(u_curr + tau * d, sys);
                f_try = obj_MMSE_fixed_P(u_try, P_curr, sys, chan);
                
                if f_try < f_prev
                     if f_try < best_f
                        best_f = f_try;
                        best_u = u_try;
                        updated_pos = true;
                     end
                     break;
                else
                    tau = tau * alg.kappa;
                end
            end
        end
        
        % 4. Update Position
        if updated_pos
            u_curr = best_u;
        end
        
        % 5. Update Power P and W
        H_new = get_H_matrix(u_curr, sys, chan);
        
        % Update P (Iterate a few times to stabilize)
        p_temp = diag(P_curr);
        for sub_it = 1:3 % Increase sub-iterations slightly for stability
            P_mat_temp = diag(p_temp);
            W_new = (H_new * P_mat_temp * H_new' + sys.sigma2 * eye(sys.N)) \ H_new;
            [p_new, ~, ~, ~, valid] = solve_power_linear_eq(H_new, W_new, sys);
            if valid
                p_temp = p_new;
            else
                break; % Keep old P if new one is invalid
            end
        end
        P_curr = diag(p_temp);
        
        % Record Data
        curr_total_pwr = sum(p_temp);
        p_hist = [p_hist; curr_total_pwr];
        
        [s_n, i_n] = calc_metrics(H_new, W_new, p_temp, sys);
        sig_hist = [sig_hist; s_n];
        int_hist = [int_hist; i_n];
        
        % Convergence Check
        if abs(curr_total_pwr - f_prev) < alg.epsilon
            break;
        end
        f_prev = curr_total_pwr;
    end
end

% Objective for Algo 2 Position Update: Eq (22a)
% f(u, P) = || (D - Psi)^-1 * b ||_1
function val = obj_MMSE_fixed_P(u_vec, P_mat, sys, chan)
    H = get_H_matrix(u_vec, sys, chan);
    p_vec = diag(P_mat);
    
    % 1. Compute W_MMSE based on Fixed P (Eq 17)
    W = (H * P_mat * H' + sys.sigma2 * eye(sys.N)) \ H;
    
    % 2. Compute Target Power p_hat (Eq 20)
    [p_hat, ~, ~, rho, valid] = solve_power_linear_eq(H, W, sys);
    
    % 3. Check Constraint Eq (22c): Spectral Radius < 1
    if ~valid || rho >= 1 - 1e-5
        val = 1e10; % Infeasible penalty
    else
        val = sum(p_hat); % L1 norm of positive power vector
    end
end

% Helper: Solve linear equation (D - Psi)p = b
function [p_hat, D, Psi, rho, valid] = solve_power_linear_eq(H, W, sys)
    K = sys.K;
    A = abs(W' * H).^2; % A_kq = |w_k' h_q|^2
    b_vec = zeros(K, 1);
    
    for k = 1:K
        w_k = W(:, k);
        b_vec(k) = (norm(w_k)^2) * sys.sigma2;
    end
    
    % Construct D and Psi
    D_diag = zeros(K, 1);
    Psi = zeros(K, K);
    
    for k = 1:K
        D_diag(k) = A(k,k) / sys.eta;
        for q = 1:K
            if q ~= k
                Psi(k, q) = A(k, q);
            end
        end
    end
    D = diag(D_diag);
    
    % Check Spectral Radius of D^-1 * Psi
    % T = D^-1 * Psi
    T = D \ Psi; 
    rho = max(abs(eig(T)));
    
    if rho >= 1
        p_hat = ones(K, 1) * 1e5; % Dummy
        valid = false;
    else
        % p = (D - Psi)^-1 * b
        p_hat = (D - Psi) \ b_vec;
        % Numerical safeguard for nearly singular cases or slightly negative due to precision
        p_hat = max(real(p_hat), 0); 
        valid = true;
    end
end

% Helper: Calculate Normalized Signal and Interference Power (for Fig 4)
function [avg_sig, avg_int] = calc_metrics(H, W, p_vec, sys)
    % Signal power / Noise Power: A_kk * p_k / b_k
    % Interference power / Noise Power: sum(A_kq * p_q) / b_k
    
    sigs = zeros(sys.K, 1);
    ints = zeros(sys.K, 1);
    
    for k = 1:sys.K
        w_k = W(:, k);
        noise_pwr = norm(w_k,2).^2 * sys.sigma2;
        
        sig_pwr = (abs(w_k' * H(:, k))^2) * p_vec(k);
        
        int_pwr = 0;
        for q = 1:sys.K
            if q ~= k
                int_pwr = int_pwr + (abs(w_k' * H(:, q))^2) * p_vec(q);
            end
        end
        
        sigs(k) = sig_pwr / noise_pwr;
        ints(k) = int_pwr / noise_pwr;
    end
    
    avg_sig = mean(sigs);
    avg_int = mean(ints);
end


%% ---------------- Channel & Helper Functions ----------------

% Generate Channel Parameters based on Field Response Model
function chan = generate_channel_params(sys)
    chan.F_k = cell(sys.K, 1); % BS FRMs
    chan.Sigma_k = cell(sys.K, 1); % PRMs
    chan.TX_Angles = cell(sys.K, 1); % AoDs
    
    % BS Antenna Positions (UPA in y-z plane)
    % Spacing lambda/2
    d_ant = sys.lambda / 2;
    BS_pos = zeros(3, sys.N);
    idx = 1;
    for n1 = 1:sys.N1
        for n2 = 1:sys.N2
            % Centered at origin
            y = (n1 - (sys.N1+1)/2) * d_ant;
            z = (n2 - (sys.N2+1)/2) * d_ant;
            BS_pos(:, idx) = [0; y; z];
            idx = idx + 1;
        end
    end
    
    for k = 1:sys.K
        % 1. Generate Angles (AoDs and AoAs)
        % Elevation [-pi/2, pi/2], Azimuth [-pi/2, pi/2] with cos weighting
        % Simplified: Uniform for demo
        AoD_el = (rand(sys.L, 1) - 0.5) * pi; 
        AoD_az = (rand(sys.L, 1) - 0.5) * pi;
        AoA_el = (rand(sys.L, 1) - 0.5) * pi;
        AoA_az = (rand(sys.L, 1) - 0.5) * pi;
        
        chan.TX_Angles{k} = [AoD_el, AoD_az];
        
        % 2. Calculate Receiver FRM F_k (Constant) [N x L]
        % Equation (3b)
        F_mat = zeros(sys.N, sys.L);
        for n = 1:sys.N
            for l = 1:sys.L
                % Path difference at BS
                % rho = X_n*vartheta + Y_n*varphi + Z_n*omega
                % Here X_n = 0 for our UPA
                v_n = BS_pos(:, n);
                theta = AoA_el(l); phi = AoA_az(l);
                
                % Direction cosines
                % vartheta = cos(theta)*cos(phi);
                varphi_r = cos(theta)*sin(phi);
                omega_r = sin(theta);
                
                rho_r = v_n(1)*0 + v_n(2)*varphi_r + v_n(3)*omega_r;
                F_mat(n, l) = exp(1j * 2*pi/sys.lambda * rho_r);
            end
        end
        chan.F_k{k} = transpose(F_mat); % Dimensions: L x N
        
        % 3. Path Response Matrix Sigma_k
        % Rayleigh fading coefficients
        % Path loss model: g0 * d^-alpha
        dist = sqrt(rand*(100^2 - 20^2) + 20^2); % Uniform in d^2
        path_loss = 10^(-4) * dist^(-2.8); % g0 = -40dB = 1e-4
        
        % Complex Gaussian CN(0, path_loss/L)
        sigma_diag = sqrt(path_loss/sys.L/2) * (randn(sys.L, 1) + 1j*randn(sys.L, 1));
        chan.Sigma_k{k} = diag(sigma_diag);
    end
end

% Construct H(u) based on current positions u_vec
% u_vec is 3K x 1: [x1, y1, z1, x2, y2, z2, ...]
function H = get_H_matrix(u_vec, sys, chan)
    H = zeros(sys.N, sys.K);
    
    for k = 1:sys.K
        % Extract u_k
        idx_start = (k-1)*3 + 1;
        u_k = u_vec(idx_start : idx_start+2);
        
        % Calculate Transmit FRV g_k(u_k) [L x 1] (Eq 3a)
        angles = chan.TX_Angles{k}; % [el, az]
        g_k = zeros(sys.L, 1);
        
        for l = 1:sys.L
            theta = angles(l, 1);
            phi = angles(l, 2);
            
            vartheta = cos(theta)*cos(phi);
            varphi = cos(theta)*sin(phi);
            omega = sin(theta);
            
            rho_t = u_k(1)*vartheta + u_k(2)*varphi + u_k(3)*omega;
            g_k(l) = exp(1j * 2*pi/sys.lambda * rho_t);
        end
        
        % Eq (4): h_k = F_k^H * Sigma_k * g_k
        % F_k in struct is L x N, so F_k' is N x L
        % h_k: (N x L) * (L x L) * (L x 1) = N x 1
        H(:, k) = chan.F_k{k}' * chan.Sigma_k{k} * g_k;
    end
end

% Numerical Gradient Calculation
function grad = calc_gradient(func_handle, x_curr, delta)
    n = length(x_curr);
    grad = zeros(n, 1);
    
    % Use central difference for better accuracy? 
    % Or forward difference for speed. Let's use forward.
    f_base = func_handle(x_curr);
    
    for i = 1:n
        x_temp = x_curr;
        x_temp(i) = x_temp(i) + delta;
        f_step = func_handle(x_temp);
        grad(i) = (f_step - f_base) / delta;
    end
end

% Project Position to Feasible Region C_k
function u_proj = project_position(u, sys)
    u_proj = u;
    % Constraints are identical for all users: [-J/2, J/2]
    u_proj(u_proj > sys.region_max) = sys.region_max;
    u_proj(u_proj < sys.region_min) = sys.region_min;
end
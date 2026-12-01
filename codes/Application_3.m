clear;
clc;
close all;
N = 8;                  
M = 100;               
MC = 1000;              

theta0_deg = 20;       
theta0 = deg2rad(theta0_deg);

lambda = 1;             
d = lambda/2;           

SNR_dB = 10;
SNR = 10^(SNR_dB/10);

sigma_pos = 0.05*lambda;
p_nom = (0:N-1).' * d;
position_error = sigma_pos * randn(N,1);
p_true = p_nom + position_error;
fprintf('Nominal positions:\n');
disp(p_nom.');
fprintf('True positions:\n');
disp(p_true.');
fprintf('Position errors:\n');
disp(position_error.');
steering = @(theta,p) ...
    exp(-1j*2*pi/lambda * p * sin(theta));
s = ones(1,M);
a_true = steering(theta0,p_true);
signal_power = 1;
sigma_n2 = signal_power/SNR;
X_signal = a_true * s;

theta_grid_deg = -90:0.05:90;
theta_grid = deg2rad(theta_grid_deg);


cost_noiseless = zeros(size(theta_grid));

for k = 1:length(theta_grid)

    a_nom = steering(theta_grid(k),p_nom);

    error_vec = a_true - a_nom;

    cost_noiseless(k) = real(error_vec' * error_vec);

end

[~,idx] = min(cost_noiseless);

theta_bar = theta_grid(idx);

fprintf('\nTrue DOA       = %.4f degrees\n',theta0_deg);
fprintf('Pseudo-true DOA = %.4f degrees\n',rad2deg(theta_bar));



theta = theta_bar;

a_bar = steering(theta,p_nom);


a_theta = ...
    (-1j*2*pi/lambda*cos(theta)) ...
    .* p_nom .* a_bar;


c1 = -1j*2*pi/lambda * p_nom * cos(theta);

c2 =  1j*2*pi/lambda * p_nom * sin(theta);

a_theta_theta = (c1.^2 + c2) .* a_bar;


r_bar = a_true - a_bar;


A = (2/sigma_n2) * real( ...
        a_theta' * a_theta ...
        - a_theta_theta' * r_bar );

B = (2/sigma_n2) * real( ...
        a_theta' * a_theta );


MCRB_rad2 = (1/M) * (1/A) * B * (1/A);

MCRB_deg2 = MCRB_rad2 * (180/pi)^2;

fprintf('\n==============================\n');
fprintf('MCRB RESULTS\n');
fprintf('==============================\n');

fprintf('A = %.6e\n',A);
fprintf('B = %.6e\n',B);

fprintf('MCRB = %.6e rad^2\n',MCRB_rad2);
fprintf('MCRB = %.6e deg^2\n',MCRB_deg2);

fprintf('MCRB std = %.6f degrees\n',sqrt(MCRB_deg2));



theta_hat = zeros(MC,1);

for mc = 1:MC
    noise = sqrt(sigma_n2/2) * ...
            (randn(N,M) + 1j*randn(N,M));

    X = X_signal + noise;


    cost = zeros(size(theta_grid));

    for k = 1:length(theta_grid)
        a_nom = steering(theta_grid(k),p_nom);
        E = X - a_nom*s;
        cost(k) = real(sum(abs(E(:)).^2));
    end
    [~,idx] = min(cost);
    theta_hat(mc) = theta_grid(idx);
end
theta_hat_deg = rad2deg(theta_hat);
mean_estimate = mean(theta_hat_deg);
empirical_variance = var(theta_hat_deg,1);
bias = mean_estimate - theta0_deg;
MSE = mean((theta_hat_deg - theta0_deg).^2);

fprintf('\n==============================\n');
fprintf('MONTE-CARLO RESULTS\n');
fprintf('==============================\n');

fprintf('Mean estimate       = %.6f degrees\n',mean_estimate);

fprintf('True DOA            = %.6f degrees\n',theta0_deg);

fprintf('Pseudo-true DOA     = %.6f degrees\n', ...
        rad2deg(theta_bar));

fprintf('Bias                = %.6f degrees\n',bias);

fprintf('Empirical variance  = %.6e deg^2\n', ...
        empirical_variance);

fprintf('MSE                 = %.6e deg^2\n',MSE);

fprintf('MCRB                = %.6e deg^2\n',MCRB_deg2);



figure;

plot(theta_grid_deg,cost_noiseless,'LineWidth',1.5);
hold on;

xline(theta0_deg,'--','True DOA','LineWidth',1.5);
xline(rad2deg(theta_bar),'--','Pseudo-true DOA','LineWidth',1.5);

xlabel('DOA (degrees)');
ylabel('Noiseless LS Cost');

title('Effect of Sensor Position Errors on DOA');
grid on;


figure;

histogram(theta_hat_deg,30);

hold on;

xline(theta0_deg,'--','True DOA','LineWidth',2);
xline(rad2deg(theta_bar),'--','Pseudo-true DOA','LineWidth',2);

xlabel('Estimated DOA (degrees)');
ylabel('Number of trials');

title('Monte-Carlo DOA Estimates');

grid on;
figure;
stem(p_nom/lambda,zeros(N,1),'LineWidth',1.5);
hold on;

stem(p_true/lambda,ones(N,1),'LineWidth',1.5);

xlabel('Sensor position / wavelength');
ylabel('Array');

legend('Nominal positions','True positions');

title('Sensor Position Mismatch');

grid on;
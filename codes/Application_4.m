rng(7)

N = 4;
M = 200;
numMC = 500;
lambdaTrue = 3;
sigma2True = 2;

A = randn(N) + 1i*randn(N);
SigmaTrue = A*A';
SigmaTrue = N*SigmaTrue/trace(SigmaTrue);
SigmaTrue = (SigmaTrue + SigmaTrue')/2;

L = chol(SigmaTrue,'lower');

Xgauss = sqrt(sigma2True/2)*(randn(N,M) + 1i*randn(N,M));
Xgauss = L*Xgauss;

Z = (randn(N,M) + 1i*randn(N,M))/sqrt(2);
W = randg(lambdaTrue,1,M)/lambdaTrue;
Xstudent = sqrt(sigma2True)*L*Z./sqrt(W);

CML = (Xstudent*Xstudent')/M;
SigmaHat = N*CML/trace(CML);

figure
subplot(1,2,1)
scatter(real(Xgauss(1,:)),imag(Xgauss(1,:)),18,'filled')
axis equal
grid on
xlabel('Real part')
ylabel('Imaginary part')
title('Complex Gaussian samples')

subplot(1,2,2)
scatter(real(Xstudent(1,:)),imag(Xstudent(1,:)),18,'filled')
axis equal
grid on
xlabel('Real part')
ylabel('Imaginary part')
title('Complex Student t samples')

figure
subplot(1,3,1)
imagesc(abs(SigmaTrue))
axis image
colorbar
title('True |Sigma|')
xlabel('Column')
ylabel('Row')

subplot(1,3,2)
imagesc(abs(SigmaHat))
axis image
colorbar
title('Estimated |Sigma|')
xlabel('Column')
ylabel('Row')

subplot(1,3,3)
imagesc(abs(SigmaHat-SigmaTrue))
axis image
colorbar
title('Absolute estimation error')
xlabel('Column')
ylabel('Row')

traceHat = trace(SigmaHat);
fprintf('True trace = %.6f\n',trace(SigmaTrue))
fprintf('Estimated trace = %.6f\n',traceHat)
fprintf('Frobenius error = %.6f\n',norm(SigmaHat-SigmaTrue,'fro'))

Mvec = [20 50 100 200 500 1000];
mseM = zeros(size(Mvec));

for i = 1:numel(Mvec)
    Mnow = Mvec(i);
    err = zeros(1,numMC);
    for r = 1:numMC
        Z = (randn(N,Mnow) + 1i*randn(N,Mnow))/sqrt(2);
        W = randg(lambdaTrue,1,Mnow)/lambdaTrue;
        X = sqrt(sigma2True)*L*Z./sqrt(W);
        C = (X*X')/Mnow;
        Shat = N*C/trace(C);
        err(r) = norm(Shat-SigmaTrue,'fro')^2;
    end
    mseM(i) = mean(err);
end

figure
loglog(Mvec,mseM,'o-','LineWidth',1.5)
grid on
xlabel('Number of observations M')
ylabel('Mean squared Frobenius error')
title('Scatter matrix MSE versus sample size')

lambdaVec = [0.5 1 2 3 5 10 30];
mseLambda = zeros(size(lambdaVec));
Mfixed = 200;

for i = 1:numel(lambdaVec)
    lambda = lambdaVec(i);
    err = zeros(1,numMC);
    for r = 1:numMC
        Z = (randn(N,Mfixed) + 1i*randn(N,Mfixed))/sqrt(2);
        W = randg(lambda,1,Mfixed)/lambda;
        X = sqrt(sigma2True)*L*Z./sqrt(W);
        C = (X*X')/Mfixed;
        Shat = N*C/trace(C);
        err(r) = norm(Shat-SigmaTrue,'fro')^2;
    end
    mseLambda(i) = mean(err);
end

figure
semilogx(lambdaVec,mseLambda,'o-','LineWidth',1.5)
grid on
xlabel('Student t parameter lambda')
ylabel('Mean squared Frobenius error')
title('Scatter matrix MSE versus tail heaviness')

numMCtrace = 100;
traceValues = zeros(1,numMCtrace);

for r = 1:numMCtrace
    Z = (randn(N,M) + 1i*randn(N,M))/sqrt(2);
    W = randg(lambdaTrue,1,M)/lambdaTrue;
    X = sqrt(sigma2True)*L*Z./sqrt(W);
    C = (X*X')/M;
    Shat = N*C/trace(C);
    traceValues(r) = real(trace(Shat));
end

figure
histogram(traceValues,20)
grid on
xlabel('Trace of estimated scatter matrix')
ylabel('Number of trials')
title('Verification of trace constraint')

disp(table(Mvec(:),mseM(:),'VariableNames',{'SampleSize','MSE'}))
disp(table(lambdaVec(:),mseLambda(:),'VariableNames',{'Lambda','MSE'}))
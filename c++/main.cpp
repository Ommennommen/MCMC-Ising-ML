#include <iostream>
#include <random>
#include <cmath>
#include <fstream>
#include <vector>
#include "lattice.h"


void run(int N, int nT, double* temp, int NC, int eqSteps, int mcSteps,
         const std::string& configsFile, const std::string& tempsFile,
         bool saveObservables) {

    std::vector<double> E(nT, 0.0);
    std::vector<double> M(nT, 0.0);
    std::vector<double> C(nT, 0.0);
    std::vector<double> X(nT, 0.0);

    double n1 = 1.0/(mcSteps*N*N);
    double n2 = 1.0/(mcSteps*mcSteps*N*N);

    std::vector<int> data(nT*NC*N*N);

    for (int i = 0; i < nT; ++i){
        double iT = 1.0/temp[i];
        for (int j = 0; j < NC; ++j){
            Lattice lattice(N);
            initializeLattice(lattice);
            for (int k = 0; k < eqSteps; ++k){
                mcmc(lattice, iT);
            }
            for (int l = 0; l < lattice.N; ++l) {
                for (int m = 0; m < lattice.N; ++m) {
                    data[(i*NC + j) * N*N + l*N + m] = lattice.at(l, m);
                }
            }
        }

        double E1 = 0, M1 = 0, E2 = 0, M2 = 0;
        double iT2 = iT*iT;
        Lattice lattice(N);
        initializeLattice(lattice);
        for (int tt = 0; tt < mcSteps; ++tt) {
            mcmc(lattice, iT);
            int Ene = calcEnergy(lattice);
            int Mag = calcMag(lattice);
            E1 += Ene;
            M1 += Mag;
            M2 += Mag*Mag;
            E2 += Ene*Ene;
        }
        E[i] = n1*E1;
        M[i] = n1*M1;
        C[i] = (n1*E2 - n2*E1*E1)*iT2;
        X[i] = (n1*M2 - n2*M1*M1)*iT;

        std::cout << "Temperature " << i+1 << "/" << nT << std::endl;
    }

    saveConfigsCSV(configsFile, data, nT*NC, N*N, 0);
    saveTempLabelsCSV(tempsFile, temp, nT, NC, 0, nT*NC);

    if (saveObservables) {
        saveCSV("ising_energy.csv",   E.data(), nT);
        saveCSV("ising_mag.csv",      M.data(), nT);
        saveCSV("ising_specHeat.csv", C.data(), nT);
        saveCSV("ising_susc.csv",     X.data(), nT);
    }
}


int main() {

    // Parameters
    int N = 16;
    const int nT = 21;
    double step = (4.0 - 1.0) / (nT - 1);
    double temp[nT];
    for (int i = 0; i < nT; ++i){
        temp[i] = 1.0 + i * step;
    }
    int eqSteps = 1 << 8;
    int mcSteps  = 1 << 9;

    std::cout << "--- Generating training data (2000 configs/temp) ---" << std::endl;
    run(N, nT, temp, 2000, eqSteps, mcSteps, "ising_configs.csv", "ising_temps.csv", true);

    std::cout << "--- Generating test data (400 configs/temp) ---" << std::endl;
    run(N, nT, temp, 400, eqSteps, mcSteps, "test_ising_configs.csv", "test_ising_temps.csv", false);

    std::cout << "--- Done ---" << std::endl;

}
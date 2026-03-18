#pragma once
#include <memory>
#include <vector>
#include <string>

struct Lattice {
    int N;
    std::unique_ptr<int[]> spins;

    Lattice(int n);

    int& at(int i, int j);
    const int& at(int i, int j) const;
};
void initializeLattice(Lattice& lattice);
void mcmc(Lattice& config, double beta);
int calcEnergy(Lattice& lattice);
int calcMag(Lattice& lattice);
void saveCSV(const std::string& filename, double* arr, int size);
void saveConfigsCSV(const std::string& filename, const std::vector<int>& data, int nConfigs, int configSize, int startConfig);
void saveTempLabelsCSV(const std::string& filename, double* temp, int nT, int NC, int startRow, int endRow);
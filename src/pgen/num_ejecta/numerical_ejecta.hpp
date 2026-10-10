#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <cstdlib>
#include "athena.hpp"

struct Block {
  Real th;
  std::vector<Real> time;
  std::vector<Real> mdot;
  std::vector<Real> vel;
  std::vector<Real> temperature;
};

class NumericalEjectaData {
  private:
   std::vector<Block> data;
   size_t n_th;
   size_t n_tm;

  public:

    NumericalEjectaData(std::string filename) {

      std::ifstream file(filename);
      if (!file) {
        std::cerr << "Could not open file\n";
        std::exit(EXIT_FAILURE);
      }

      std::string dummy;

      // Discard the "#thsize" and "#tsize" label lines, then read the two
      // integers that follow them: the total number of blocks (n_th) and
      // the number of time samples per block (n_tm).
      for (size_t i = 0; i < 2; i++) {
        if (!std::getline(file, dummy)) {
          std::cerr << "File ended before metadata was finished\n";
          std::exit(EXIT_FAILURE);
        }
      }

      if (!(file >> n_th) || !(file >> n_tm)) {
        std::cerr << "Could not read n_th and n_tm from file\n";
        std::exit(EXIT_FAILURE);
      }

      // Consume the rest of the n_tm line, then discard the remaining
      // 5 column-label lines.
      // NOTE: This reader is written for DD2_M135135_M1_K2_SR.dat (the file used in
      // this setup), whose blocks are ordered
      //   theta, time, mdot [g/s], vel [cm/s], temperature [K].
      // DD2_M180_108_45km_M1_LK_SR.dat is ordered time, vel, mdot and is NOT read
      // correctly by this order.
      for (size_t i = 0; i < 6; i++) {
        if (!std::getline(file, dummy)) {
          std::cerr << "File ended before metadata was finished\n";
          std::exit(EXIT_FAILURE);
        }
      }

      auto readArray = [&file](std::vector<double>& v, size_t n_tm) -> bool {
        v.resize(n_tm);
        for (size_t i = 0; i < n_tm; ++i) {
            if (!(file >> v[i])) return false;
        }
        return true;
      };

      while (true) {
        Block b;
        std::string leftover;
        std::getline(file, leftover);
        if (!(file >> b.th)) break;
        if (!readArray(b.time, n_tm)) break;
        if (!readArray(b.mdot, n_tm)) break;
        if (!readArray(b.vel, n_tm)) break;
        if (!readArray(b.temperature, n_tm)) break;
        data.push_back(std::move(b));
      }

      // A short or malformed file would otherwise lead to out-of-bounds reads of
      // data[i] for i < n_th in the source-term setup.
      if (data.size() != n_th) {
        std::cerr << "Read " << data.size() << " theta blocks from " << filename
                  << ", expected " << n_th << "\n";
        std::exit(EXIT_FAILURE);
      }
  };

  std::vector<Block> ComputeBlocks() {
    return data;
  }

  size_t thsize() {
    return n_th;
  }

  size_t tsize() {
    return n_tm;
  }
};

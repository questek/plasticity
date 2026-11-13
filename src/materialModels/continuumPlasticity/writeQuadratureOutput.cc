#include "../../../include/continuumPlasticity.h"
#include <cstdio>
#include <fstream>
#include <iostream>

template <int dim>
void continuumPlasticity<dim>::writeQuadratureOutput(std::string _outputDirectory, unsigned int _currentIncrement){
	this->pcout << "writing Quadrature data to file\n";
	//
	//set output directory, if provided
	std::string dir(_outputDirectory);

	if (_outputDirectory.back() != '/') dir += "/";

	std::string fileName("QuadratureOutputs");
	std::string fileExtension(".csv");
	fileName += "_rank" + std::to_string(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)) + "_";
	const std::string partPathSelf =
		dir + fileName + std::to_string(_currentIncrement) + fileExtension;
	std::ofstream file(partPathSelf);
	char buffer[200];
	if (file.is_open()) {
		for (std::vector<std::vector<double> >::iterator it = outputQuadrature.begin(); it != outputQuadrature.end(); ++it) {
			for (std::vector<double>::iterator it2 = it->begin(); it2 != it->end(); ++it2) {
				sprintf(buffer, "%8.5e ,", *it2);
				file << buffer;
			}
			file << std::endl;
		}
		file.close();
		if (!file.good()) {
			// close() does the final flush, so a full disk can surface only here.
			std::cerr << "rank "
			          << dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)
			          << ": quadrature part file '" << partPathSelf
			          << "' was not written completely; its final flush did not reach the"
			             " filesystem.\n";
			MPI_Abort(this->mpi_communicator, 1);
		}
	}
	else {
		// Rank-local: report on cerr (pcout is rank 0 only) and abort the job.
		std::cerr << "rank "
		          << dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)
		          << ": unable to open '" << partPathSelf
		          << "' for writing quadrature outputs.\n";
		MPI_Abort(this->mpi_communicator, 1);
	}

	//join files from all processors into a single file on processor 0
	//and delete individual processor files
	MPI_Barrier(MPI_COMM_WORLD);
	if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0) {
		std::string fileName2("QuadratureOutputs");
		const std::string aggregatePath =
			dir + fileName2 + std::to_string(_currentIncrement) + fileExtension;
		std::ofstream file2(aggregatePath);
		// A part file is removed only once its contents are flushed to the aggregate without a stream error.
		unsigned int copied = 0, empty = 0, missing = 0, failed = 0;
		if (!file2.is_open()) {
			std::cerr << "rank 0: unable to open '" << aggregatePath
			          << "' to concatenate the per-rank quadrature files.\n"
			          << "  Every per-rank file is being KEPT so the data is not lost.\n";
			return;
		}
		for (unsigned int proc = 0; proc<dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD); proc++) {
			std::string fileName3("QuadratureOutputs");
			fileName3 += "_rank" + std::to_string(proc) + "_";
			const std::string partPath =
				dir + fileName3 + std::to_string(_currentIncrement) + fileExtension;
			std::ifstream file3(partPath, std::ios::binary);
			if (!file3.is_open()) {
				++missing;
				std::cerr << "rank 0: quadrature part file '" << partPath
				          << "' is missing; rank " << proc
				          << "'s data is absent from " << aggregatePath << "\n";
				continue;
			}
			if (file3.peek() == std::char_traits<char>::eof()) {
				// A rank with no cells leaves an empty part.
				++empty;
				file3.close();
				// stdout: a stale part file loses no data.
				if (std::remove(partPath.c_str()) != 0)
					this->pcout << "rank 0: could not remove empty part file '" << partPath << "'\n";
				continue;
			}
			file2 << file3.rdbuf();
			// good() reflects only what has been flushed.
			file2.flush();
			// A short write ends the copy without setting failbit; only a drained source proves it.
			file3.peek();
			const bool landed = file2.good() && file3.eof() && !file3.bad();
			file3.close();
			if (!landed) {
				++failed;
				file2.clear();   // do not let one failure suppress the remaining ranks
				std::cerr << "rank 0: failed to append '" << partPath << "' to "
				          << aggregatePath << "; KEEPING the part file.\n";
				continue;
			}
			++copied;
			if (std::remove(partPath.c_str()) != 0)
				this->pcout << "rank 0: could not remove part file '" << partPath << "'\n";
		}
		file2.close();
		const bool aggregateFailed = !file2.good();
		if (missing || failed || aggregateFailed) {
			std::cerr << "rank 0: " << aggregatePath << " is INCOMPLETE -- "
			          << copied << " rank(s) appended, " << empty << " empty, "
			          << missing << " missing, " << failed << " failed to append."
			             " Part files for the missing and failed ranks were kept.\n";
			if (aggregateFailed)
				std::cerr << "  The aggregate stream itself failed to write: its final flush"
				             " did not reach the filesystem, so the ranks counted as appended"
				             " may also be truncated and their part files are already gone.\n";
		}
		else {
			this->pcout << "  quadrature output: " << copied << " rank file(s) joined";
			if (empty) this->pcout << ", " << empty << " empty (ranks with no locally owned cells)";
			this->pcout << "\n";
		}
	}
}

#include "../../../include/continuumPlasticity_template_instantiations.h"

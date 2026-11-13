##
#  CMake script for the reference external constitutive model. It needs a C compiler only (no
#  deal.II). "cmake . && make" in this directory builds libelastic.so here, where
#  applications/crystalPlasticity/fcc/simpleTension_ExternalElastic/prm.prm looks for it.
##

CMAKE_MINIMUM_REQUIRED(VERSION 3.5)

PROJECT(elastic C)
if (NOT CMAKE_BUILD_TYPE)
	SET(CMAKE_BUILD_TYPE Release)
endif()

ADD_LIBRARY(elastic SHARED elastic.c)
TARGET_INCLUDE_DIRECTORIES(elastic PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../include)

# Export only the three interface functions
SET_TARGET_PROPERTIES(elastic PROPERTIES
	C_STANDARD 99
	C_VISIBILITY_PRESET hidden
	LINK_FLAGS "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/elastic.map -Wl,--no-undefined")

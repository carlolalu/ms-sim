from ms_sim.run_with_configs import get_sim_with_config_params_from


def main() -> None:
    time_steps, aiding_times, amoebas_positions, camp_positions_per_interval = (
        get_sim_with_config_params_from("standard.yaml")
    )

    print("The time steps are:")
    print(time_steps)
    print("Among these, the aiding times (initial time, birth times, final_time) are:")
    print(aiding_times)

    # print("################################")
    # print(amoebas_positions)

    # print("################################")
    # print(camp_positions_per_interval)


if __name__ == "__main__":
    main()

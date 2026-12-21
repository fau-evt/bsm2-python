from bsm2_python.bsm2.adm1_bsm2 import ADM1Reactor


class ADM1Performance:
    """Class for ADM1 reactor performance variables.

    Parameters
    ----------
    adm1_obj : ADM1Reactor
        ADM1Reactor instance.

    Attributes
    ----------
    dim : np.ndarray(2)
        Reactor dimensions of the anaerobic digestor [m³]. \n
        [V_LIQ, V_GAS]
    hydrogen_concentration : float
        Concentration of hydrogen in the biogas [mol ⋅ m⁻³].
    methane_concentration : float
        Concentration of methane in the biogas [mol ⋅ m⁻³].
    carbon_dioxide_concentration : float
        Concentration of carbon dioxide in the biogas [mol ⋅ m⁻³].
    """

    def __init__(self, adm1_obj: ADM1Reactor):
        self.dim = adm1_obj.dim
        self.hydrogen_concentration = 0
        self.methane_concentration = 0
        self.carbon_dioxide_concentration = 0

    def energy_consumption(self, t_new, t_old, rho_h2o=997, cp_h2o=4182):
        """Returns the energy required to heat up the reactor from t_old to t_new.

        Parameters
        ----------
        t_new : float
            The new temperature of the reactor [K].
        t_old : float
            The old temperature of the reactor [K].
        rho_h2o : float
            The density of water [kg ⋅ m⁻³].
        cp_h2o : float
            The specific heat capacity of water [J ⋅ (kg ⋅ K)⁻¹].

        Returns
        -------
        heat_in_kwh : float
            Energy required to heat up the reactor [kWh].
        """

        vol_reactor = self.dim[0]
        # Q = mcΔT
        heat_in_joules = rho_h2o * vol_reactor * cp_h2o * (t_new - t_old)
        heat_in_kwh = heat_in_joules / (3600 * 1000)  # Convert from joules to kilowatts

        return heat_in_kwh

    def reactor_temperature(self, heat_in_kwh, t_old, rho_h2o=997, cp_h2o=4182):
        """Returns the new temperature of the reactor after energy has been supplied to the reactor.

        Parameters
        ----------
        heat_in_kwh : float
            Energy supplied to heat up the reactor [kWh].
        t_old : float
            The old temperature of the reactor [K].
        rho_h2o : float
            The density of water [kg ⋅ m⁻³].
        cp_h2o : float
            The specific heat capacity of water [J ⋅ (kg ⋅ K)⁻¹].

        Returns
        -------
        t_new : float
            The new temperature of the reactor [K].
        """

        vol_reactor = self.dim[0]
        t_new = t_old + (heat_in_kwh * 3600 * 1000) / (rho_h2o * vol_reactor * cp_h2o)
        return t_new

    def biogas_productions(
        self,
        hydrogen_concentration,
        methane_concentration,
        carbon_dioxide_concentration,
        gas_volume=None,
    ):
        """Returns the total biogas energy [kWh] for a given gas volume (defaults to headspace V_GAS).

        Parameters
        ----------
        hydrogen_concentration : float
            Hydrogen concentration in the biogas [mol ⋅ m⁻³].
        methane_concentration : float
            Methane concentration in the biogas [mol ⋅ m⁻³].
        carbon_dioxide_concentration : float
            Carbon dioxide concentration in the biogas [mol ⋅ m⁻³].
        gas_volume : float (optional)
            Gas volume [m³] (or volume produced over a step) to scale concentrations by.
            Defaults to `self.dim[1]` (`V_GAS`, headspace inventory).

        Returns
        -------
        total_energy_kwh : float
            Total biogas energy [kWh].
        """

        # convert the concentration to kg/m3
        hydrogen_concentration = hydrogen_concentration * 2.016 / 1000
        methane_concentration = methane_concentration * 16.04 / 1000
        carbon_dioxide_concentration = carbon_dioxide_concentration * 44.01 / 1000
        # calculate the total energy in the biogas
        self.hydrogen_concentration = hydrogen_concentration
        self.methane_concentration = methane_concentration
        self.carbon_dioxide_concentration = carbon_dioxide_concentration
        methane_lhv = 50.014 / 3.6  # [kWh/kg] (50.014 MJ/kg)
        hydrogen_lhv = 33  # [kWh/kg]
        volume = self.dim[1] if gas_volume is None else gas_volume
        total_energy_kwh = (
            self.hydrogen_concentration * hydrogen_lhv + self.methane_concentration * methane_lhv
        ) * volume
        return total_energy_kwh

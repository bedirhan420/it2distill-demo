# Rule base: gaussian-nie_tan-r16-o0-bin-cb2-cov0.1 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

9. **IF** lidar 10 is mostly very low **THEN** hip 1 torque +0.59, knee 1 torque +0.76, hip 2 torque -0.40, knee 2 torque -0.36  
   _support 0.33, dominant in 72% of states_
10. **IF** hull angular velocity is mostly positive **AND** hip 1 speed is positive to strongly positive **AND** knee 2 angle is mostly strongly positive **THEN** hip 1 torque -1.42, knee 1 torque -2.00, hip 2 torque +1.31, knee 2 torque -1.75  
   _support 0.07, dominant in 1% of states_
8. **IF** knee 2 angle is mostly negative **THEN** hip 1 torque -2.00, knee 1 torque +0.71, hip 2 torque +0.51, knee 2 torque +2.00  
   _support 0.06, dominant in 9% of states_
2. **IF** hull angular velocity is mostly positive **AND** vertical velocity is mostly negative **AND** hip 1 speed is mostly positive **AND** knee 1 angle is mostly strongly positive **AND** leg 1 contact is not in contact **AND** knee 2 angle is mostly negative **THEN** hip 1 torque +2.00, knee 1 torque -2.00, hip 2 torque -2.00, knee 2 torque +2.00  
   _support 0.06, dominant in 1% of states_
13. **IF** vertical velocity is mostly negative **AND** knee 2 angle is strongly negative to negative **THEN** hip 1 torque -0.17, knee 1 torque -2.00, hip 2 torque +2.00, knee 2 torque +2.00  
   _support 0.05, dominant in 5% of states_
14. **IF** horizontal velocity is strongly negative to near zero **AND** lidar 1 is mostly very low **THEN** hip 1 torque -2.00, knee 1 torque +2.00, hip 2 torque +1.94, knee 2 torque +1.82  
   _support 0.05, dominant in 0% of states_
6. **IF** hull angular velocity is mostly negative **AND** vertical velocity is mostly strongly positive **AND** hip 1 angle is positive to strongly positive **AND** hip 1 speed is mostly positive **AND** knee 2 angle is mostly strongly negative **THEN** hip 1 torque -2.00, knee 1 torque +2.00, hip 2 torque +0.99, knee 2 torque +2.00  
   _support 0.05, dominant in 0% of states_
1. **IF** hull angle is mostly negative **AND** vertical velocity is mostly near zero **AND** knee 2 angle is near zero to strongly positive **THEN** hip 1 torque +0.53, knee 1 torque +1.41, hip 2 torque -2.00, knee 2 torque -1.73  
   _support 0.05, dominant in 1% of states_
11. **IF** hull angle is strongly negative to negative **AND** hull angular velocity is mostly positive **AND** hip 2 angle is mostly strongly positive **THEN** hip 1 torque +1.25, knee 1 torque -2.00, hip 2 torque -2.00, knee 2 torque -2.00  
   _support 0.05, dominant in 7% of states_
16. **IF** hip 2 speed is mostly strongly negative **AND** knee 2 angle is mostly strongly positive **AND** lidar 10 is mostly very high **THEN** hip 1 torque -1.20, knee 1 torque +1.51, hip 2 torque +2.00, knee 2 torque -2.00  
   _support 0.05, dominant in 1% of states_
3. **IF** hull angular velocity is strongly negative to negative **AND** vertical velocity is mostly negative **AND** hip 1 angle is mostly strongly positive **AND** knee 2 speed is strongly negative to near zero **THEN** hip 1 torque -2.00, knee 1 torque +1.40, hip 2 torque -2.00, knee 2 torque -1.57  
   _support 0.04, dominant in 0% of states_
5. **IF** knee 1 speed is strongly negative to negative **AND** leg 1 contact is not in contact **AND** knee 2 angle is mostly near zero **THEN** hip 1 torque +2.00, knee 1 torque +1.81, hip 2 torque -2.00, knee 2 torque -2.00  
   _support 0.04, dominant in 0% of states_
7. **IF** hip 1 angle is mostly strongly negative **AND** knee 2 speed is near zero to strongly positive **THEN** hip 1 torque +1.86, knee 1 torque +0.55, hip 2 torque +2.00, knee 2 torque +0.01  
   _support 0.03, dominant in 0% of states_
15. **IF** hip 2 angle is mostly near zero **THEN** hip 1 torque -1.34, knee 1 torque -0.27, hip 2 torque -2.00, knee 2 torque +2.00  
   _support 0.03, dominant in 2% of states_
4. **IF** vertical velocity is mostly strongly positive **AND** knee 1 angle is near zero to strongly positive **THEN** hip 1 torque -0.89, knee 1 torque -2.00, hip 2 torque +1.95, knee 2 torque +0.32  
   _support 0.03, dominant in 0% of states_
12. **IF** *(always applicable)* **THEN** hip 1 torque -0.19, knee 1 torque -2.00, hip 2 torque +0.45, knee 2 torque -1.41  
   _support 0.02, dominant in 1% of states_

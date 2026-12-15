# Rule base: gaussian-nie_tan-r12-o0-bin-cb1-ms0.8-cov0.1 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

7. **IF** x velocity is positive to strongly positive **AND** y velocity is strongly negative to near zero **AND** angular velocity is mostly positive **THEN** main engine ON ~59%, side engine off [raw +0.18, -0.16]  
   _support 0.17, dominant in 18% of states_
1. **IF** x velocity is mostly negative **AND** tilt angle is near zero to strongly positive **AND** angular velocity is mostly negative **THEN** main engine ON ~64%, side engine off [raw +0.29, +0.35]  
   _support 0.14, dominant in 15% of states_
8. **IF** x velocity is mostly negative **AND** tilt angle is mostly near zero **AND** angular velocity is mostly positive **THEN** main engine off, side engine off [raw -0.35, +0.48]  
   _support 0.13, dominant in 16% of states_
4. **IF** y height is mostly high **AND** x velocity is positive to strongly positive **AND** y velocity is strongly negative to near zero **AND** tilt angle is mostly negative **AND** angular velocity is mostly strongly positive **THEN** main engine ON ~66%, side engine off [raw +0.33, -0.23]  
   _support 0.13, dominant in 12% of states_
3. **IF** y height is high to very high **AND** x velocity is strongly negative to negative **AND** y velocity is strongly negative to near zero **AND** tilt angle is mostly negative **AND** angular velocity is mostly negative **THEN** main engine ON ~55%, fire right engine [raw +0.09, +0.57]  
   _support 0.11, dominant in 11% of states_
11. **IF** y height is medium to very high **AND** x velocity is mostly strongly negative **AND** y velocity is strongly negative to near zero **AND** tilt angle is strongly negative to negative **AND** angular velocity is mostly strongly negative **THEN** main engine ON ~70%, fire left engine [raw +0.41, -0.58]  
   _support 0.09, dominant in 9% of states_
10. **IF** x position is mostly positive **AND** x velocity is mostly positive **AND** tilt angle is strongly negative to negative **AND** angular velocity is mostly negative **THEN** main engine off, fire left engine [raw -0.36, -0.71]  
   _support 0.09, dominant in 6% of states_
5. **IF** x velocity is mostly negative **AND** tilt angle is strongly positive **AND** angular velocity is mostly positive **THEN** main engine off, fire right engine [raw -0.09, +0.81]  
   _support 0.06, dominant in 5% of states_
9. **IF** y height is very high **AND** x velocity is mostly negative **AND** y velocity is near zero to strongly positive **THEN** main engine off, side engine off [raw -0.99, +0.00]  
   _support 0.03, dominant in 3% of states_
6. **IF** angular velocity is strongly negative **THEN** main engine ON ~53%, fire left engine [raw +0.06, -0.86]  
   _support 0.02, dominant in 2% of states_
2. **IF** x position is strongly negative **AND** tilt angle is mostly near zero **AND** angular velocity is mostly negative **THEN** main engine off, side engine off [raw -0.02, +0.34]  
   _support 0.02, dominant in 1% of states_
12. **IF** angular velocity is strongly positive **THEN** main engine ON ~52%, fire right engine [raw +0.05, +0.97]  
   _support 0.01, dominant in 1% of states_

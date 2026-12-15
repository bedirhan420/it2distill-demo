# Rule base: gaussian-nie_tan-r12-o0-bin-cov0.1 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

12. **IF** x velocity is mostly strongly negative **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine ON ~81%, fire right engine [raw +0.61, +0.78]  
   _support 0.18, dominant in 28% of states_
1. **IF** x position is mostly strongly negative **AND** x velocity is mostly strongly negative **AND** y velocity is strongly negative to near zero **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine ON ~100%, fire right engine [raw +1.82, +2.72]  
   _support 0.17, dominant in 32% of states_
6. **IF** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **THEN** main engine ON ~67%, fire left engine [raw +0.35, -0.97]  
   _support 0.15, dominant in 10% of states_
11. **IF** y height is mostly medium **AND** x velocity is mostly strongly positive **AND** y velocity is strongly negative to near zero **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** left leg is not in contact **THEN** main engine ON ~100%, fire left engine [raw +2.76, -1.61]  
   _support 0.14, dominant in 25% of states_
3. **IF** y height is high to very high **AND** x velocity is mostly strongly negative **AND** y velocity is mostly near zero **AND** tilt angle is mostly positive **AND** angular velocity is mostly strongly positive **AND** left leg is not in contact **THEN** main engine off, fire right engine [raw -3.39, +1.65]  
   _support 0.12, dominant in 3% of states_
7. **IF** y height is mostly very high **AND** x velocity is mostly strongly positive **AND** y velocity is mostly near zero **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** left leg is not in contact **THEN** main engine off, fire left engine [raw -2.33, -4.36]  
   _support 0.11, dominant in 1% of states_
5. **IF** y height is mostly high **AND** x velocity is mostly strongly negative **AND** y velocity is near zero to strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine off, fire right engine [raw -2.40, +2.03]  
   _support 0.05, dominant in 0% of states_
9. **IF** y height is high to very high **AND** y velocity is mostly strongly positive **THEN** main engine off, fire right engine [raw -0.66, +0.89]  
   _support 0.03, dominant in 1% of states_
10. **IF** y velocity is near zero to strongly positive **AND** tilt angle is strongly negative to negative **AND** angular velocity is mostly strongly negative **THEN** main engine off, fire left engine [raw -1.57, -2.57]  
   _support 0.02, dominant in 0% of states_
4. **IF** *(always applicable)* **THEN** main engine ON ~84%, side engine off [raw +0.68, +0.02]  
   _support 0.02, dominant in 0% of states_
8. **IF** *(always applicable)* **THEN** main engine off, side engine off [raw -0.20, +0.19]  
   _support 0.01, dominant in 0% of states_
